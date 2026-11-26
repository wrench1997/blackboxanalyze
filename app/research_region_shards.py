"""Lossless bounded region chunks; every chunk commits before its manifest.

Storage only: no candidate, token, feature or model-input filtering. A failed
commit leaves recoverable chunks but never publishes a completed manifest.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


SCHEMA='research-region-chunks-v1'
CHUNK_BYTES=8*1024*1024


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
                                    ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def serialized(value):
    return (json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()


def save_package(path,package,writer,file_hash,*,max_bytes=CHUNK_BYTES):
    path=Path(path)
    clean={k:v for k,v in package.items() if k!='content_sha256'}
    manifest=dict(storage_schema=SCHEMA,local_only=True,package_sha256=digest(clean),
                  metadata={k:v for k,v in clean.items() if k!='versions'},versions={})
    for role,version in clean['versions'].items():
        refs=[]; pending=[]; used=0
        def document(rows):
            return dict(local_only=True,package=clean['package'],role=role,
                        chunk_index=len(refs),regions=rows)
        def flush(rows):
            doc=document(rows)
            # Include room for the writer's content_sha256 field.
            if len(serialized(doc))+100>max_bytes:
                raise ValueError('explicit region chunk capacity exceeded')
            destination=path.parent/(path.stem+'-'+role+'-'+str(len(refs))+'.regions.json')
            writer(destination,doc,'dependency_regions_chunk')
            refs.append(dict(file=destination.name,sha256=file_hash(destination),count=len(rows)))
        for region in version['regions']:
            rendered=serialized(region)
            # A list member is indented four spaces relative to a root object.
            size=len(rendered)+4*rendered.count(b'\n')+2
            if pending and used+size+len(serialized(document([])))+100>max_bytes:
                flush(pending); pending=[]; used=0
            pending.append(region); used+=size
        if pending:
            flush(pending)
        manifest['versions'][role]=dict(metadata={k:v for k,v in version.items() if k!='regions'},
                                        region_count=len(version['regions']),chunks=refs)
    # Last write is the commit marker for the complete, hash-bound package.
    writer(path,manifest,'dependency_source_pair_manifest')
    return clean


def load_package(path,reader,file_hash):
    path=Path(path); manifest=reader(path)
    if manifest.get('storage_schema')!=SCHEMA:
        raise ValueError('unexpected package storage schema')
    package=dict(manifest['metadata']); package['versions']={}
    for role,version in manifest['versions'].items():
        regions=[]
        for index,ref in enumerate(version['chunks']):
            target=(path.parent/ref['file']).resolve()
            if target.parent!=path.parent.resolve() or target.name!=ref['file']:
                raise ValueError('region chunk path escaped package directory')
            if file_hash(target)!=ref['sha256']:
                raise ValueError('region chunk file hash mismatch')
            chunk=reader(target)
            if (chunk['package']!=package['package'] or chunk['role']!=role or chunk['chunk_index']!=index
                    or len(chunk['regions'])!=ref['count']):
                raise ValueError('region chunk identity or count mismatch')
            regions.extend(chunk['regions'])
        if len(regions)!=version['region_count']:
            raise ValueError('region count mismatch')
        package['versions'][role]=dict(version['metadata'],regions=regions)
    if digest(package)!=manifest['package_sha256']:
        raise ValueError('reassembled package hash mismatch')
    return package
