"""Versioned FPL refreshes. Publish only complete, validated snapshots."""
from datetime import datetime, timezone
from pathlib import Path
import json
import shutil
import tempfile
import threading
import time
import uuid
import requests
from engine import ROOT, SOURCE, read_json

STORE = ROOT / 'live_data'
LOCK = threading.Lock()
API = 'https://fantasy.premierleague.com/api/'
CHECK_SECONDS = 900
HISTORY_SECONDS = 21600


def completed(bootstrap):
    return sorted(int(e['id']) for e in bootstrap['events'] if e.get('finished') and e.get('data_checked', False))


def active_snapshot(store=STORE):
    pointer = store / 'current.json'
    if pointer.exists():
        version = read_json(pointer)['version']
        if Path(version).name != version:
            raise ValueError('Invalid snapshot version.')
        root = store / version
        return read_json(root / 'bootstrap.json'), root, read_json(root / 'metadata.json')
    b = read_json(SOURCE / 'api_cache/bootstrap.json')
    return b, SOURCE / 'api_cache' / b['events'][0]['deadline_time'][:4], {
        'version':'original', 'fetched_at':read_json(SOURCE / 'dataset_report.json')['created_at'],
        'history_at':read_json(SOURCE / 'dataset_report.json')['created_at'],
        'history_timestamp':0, 'completed':completed(b), 'source':'Bundled snapshot'}


def atomic_json(path, value):
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value), encoding='utf-8')
    temp.replace(path)


def validate_bootstrap(b):
    if not isinstance(b, dict) or not b.get('elements') or not b.get('events') or not b.get('teams'):
        raise ValueError('FPL returned an incomplete player database.')
    ids=[p['id'] for p in b['elements']]
    if len(ids)!=len(set(ids)):
        raise ValueError('Duplicate player IDs in response.')
    for p in b['elements']:
        for key in ['web_name','first_name','second_name','team','element_type','now_cost','total_points','minutes']:
            if key not in p: raise ValueError(f'Missing player field {key}')


def refresh(force=False, progress=None, store=STORE, session=None, pause=.2, clock=time.time):
    """Metadata check <= once/15min; histories <= once/6h unless completed GWs change.

    Manual button forces history fetch (still 60s duplicate-click guard).
    Failed calls leave current pointer and frozen original/ model data untouched.
    The optional injected session/clock support offline failure tests.
    """
    if not LOCK.acquire(blocking=False):
        return 'A refresh is already running in another session.'
    stage=None
    own_session=session is None
    session=session or requests.Session()
    try:
        store.mkdir(exist_ok=True, parents=True)
        now=clock()
        state_path=store / 'last_check.json'
        state=read_json(state_path) if state_path.exists() else {}
        if now-state.get('timestamp',0)<(60 if force else CHECK_SECONDS):
            return 'Recently checked; using cached data.'
        atomic_json(state_path, {'timestamp':now})
        old_b, old_root, old_meta=active_snapshot(store)

        def fetch(endpoint):
            for attempt in range(3):
                try:
                    if pause: time.sleep(pause)
                    r=session.get(API+endpoint,timeout=(10,30))
                    r.raise_for_status()
                    return r.json()
                except (requests.RequestException,ValueError):
                    if attempt==2: raise
                    if pause: time.sleep(2**attempt)

        b=fetch('bootstrap-static/')
        validate_bootstrap(b)
        fixtures=fetch('fixtures/')
        if not isinstance(fixtures,list) or not fixtures:
            raise ValueError('FPL returned an empty or invalid fixture list.')
        ids={p['id'] for p in b['elements']}
        season=b['events'][0]['deadline_time'][:4]
        new_history=(force or season!=old_b['events'][0]['deadline_time'][:4]
                     or ids!={p['id'] for p in old_b['elements']}
                     or completed(b)!=old_meta['completed']
                     or now-old_meta.get('history_timestamp',0)>=HISTORY_SECONDS)
        stage=Path(tempfile.mkdtemp(prefix='stage-',dir=store))
        (stage/'bootstrap.json').write_text(json.dumps(b),encoding='utf-8')
        (stage/'fixtures.json').write_text(json.dumps(fixtures),encoding='utf-8')
        for number,p in enumerate(b['elements'],1):
            path=stage/f"player_{p['id']}.json"
            if new_history:
                detail=fetch(f"element-summary/{p['id']}/")
                if not isinstance(detail,dict) or not isinstance(detail.get('history'),list):
                    raise ValueError(f"Invalid history for player {p['id']}")
                if any(int(h.get('element',-1))!=int(p['id']) for h in detail['history']):
                    raise ValueError('History belongs to a different player.')
                path.write_text(json.dumps(detail),encoding='utf-8')
            else:
                shutil.copy2(old_root/path.name,path)
            if progress: progress(number/len(b['elements']),f"{'Fetching' if new_history else 'Reusing'} histories: {number}/{len(b['elements'])}")
        fetched=datetime.fromtimestamp(now,timezone.utc).isoformat()
        version='snapshot-'+uuid.uuid4().hex
        metadata={'version':version,'source':'Official FPL API','fetched_at':fetched,
                  'history_at':fetched if new_history else old_meta['history_at'],
                  'history_timestamp':now if new_history else old_meta['history_timestamp'],
                  'completed':completed(b),'season':season}
        (stage/'metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
        stage.rename(store/version)
        stage=None
        atomic_json(store/'current.json',{'version':version})
        # Retain current and previous snapshots; failed staging never becomes current.
        keep={version,old_meta['version']}
        for p in store.glob('snapshot-*'):
            if p.name not in keep and p.is_dir(): shutil.rmtree(p,ignore_errors=True)
        return 'Updated players, fixtures and histories.' if new_history else 'Updated player availability and fixtures; reused cached histories.'
    finally:
        if stage and stage.exists(): shutil.rmtree(stage,ignore_errors=True)
        if own_session: session.close()
        LOCK.release()
