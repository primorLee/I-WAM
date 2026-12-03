"""Lossless, bounded-memory checkpoint transport and verified reassembly.

This transforms bytes only: no tensor conversion, quantization, or optimizer
changes. Download RESTORE.json and every listed part into one directory, then:
    python RESTORE_CHECKPOINT.py RESTORE.json --output /path/checkpoint.pt
Compressed parts require numpy and zstandard (pip install numpy zstandard).
Legacy raw parts may be mixed with compressed parts after an interrupted transfer.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import struct

MAGIC = b'ICLCSH1\0'
ENCODING = 'zstd1-byte-shuffle4-v1'
BLOCK_BYTES = 32 * 2**20
HEADER = struct.Struct('<II')


def digest_file(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 2**20), b''):
            result.update(block)
    return result.hexdigest()


def shuffle4(data, inverse=False):
    import numpy as np
    aligned = len(data) - len(data) % 4
    if not aligned:
        return data
    array = np.frombuffer(data[:aligned], dtype=np.uint8)
    shape = (4, -1) if inverse else (-1, 4)
    return array.reshape(shape).T.copy().tobytes() + data[aligned:]


def encode_range(source, destination, offset, length):
    import zstandard as zstd
    if offset < 0 or length < 0:
        raise ValueError('Invalid source range')
    compressor = zstd.ZstdCompressor(level=1, write_checksum=True)
    checksum = hashlib.sha256()
    with Path(source).open('rb') as src, Path(destination).open('wb') as out:
        src.seek(offset)
        out.write(MAGIC)
        left = length
        while left:
            block = src.read(min(left, BLOCK_BYTES))
            if not block:
                raise ValueError('Source ended before requested range')
            checksum.update(block)
            encoded = compressor.compress(shuffle4(block))
            out.write(HEADER.pack(len(block), len(encoded)))
            out.write(encoded)
            left -= len(block)
        out.write(HEADER.pack(0, 0))
    return {'encoding': ENCODING, 'decoded_sha256': checksum.hexdigest(), 'length': length}


def decoded_blocks(path, encoding):
    if encoding == 'raw':
        with Path(path).open('rb') as stream:
            yield from iter(lambda: stream.read(BLOCK_BYTES), b'')
        return
    if encoding != ENCODING:
        raise ValueError('Unsupported checkpoint encoding: ' + str(encoding))
    import zstandard as zstd
    decoder = zstd.ZstdDecompressor()
    with Path(path).open('rb') as stream:
        if stream.read(len(MAGIC)) != MAGIC:
            raise ValueError('Wrong compressed part header')
        while True:
            header = stream.read(HEADER.size)
            if len(header) != HEADER.size:
                raise ValueError('Missing compressed part terminator')
            raw_bytes, packed_bytes = HEADER.unpack(header)
            if raw_bytes == packed_bytes == 0:
                if stream.read(1):
                    raise ValueError('Trailing compressed part data')
                return
            if not (0 < raw_bytes <= BLOCK_BYTES and 0 < packed_bytes <= BLOCK_BYTES + 2**20):
                raise ValueError('Invalid compressed block lengths')
            payload = stream.read(packed_bytes)
            if len(payload) != packed_bytes:
                raise ValueError('Truncated compressed block')
            block = decoder.decompress(payload, max_output_size=raw_bytes)
            if len(block) != raw_bytes:
                raise ValueError('Decoded block length mismatch')
            yield shuffle4(block, inverse=True)


def verify_decoded(path, expected_length, expected_sha256, encoding=ENCODING):
    checksum = hashlib.sha256()
    size = 0
    for block in decoded_blocks(path, encoding):
        checksum.update(block)
        size += len(block)
    if size != expected_length or checksum.hexdigest() != expected_sha256:
        raise ValueError('Lossless checkpoint restore verification failed')


def restore_checkpoint(index_path, output):
    index_path, output = Path(index_path), Path(output)
    index = json.loads(index_path.read_text())
    if output.exists():
        if output.stat().st_size == index['checkpoint_bytes'] and digest_file(output) == index['checkpoint_sha256']:
            return {'already_verified': True, 'output': str(output)}
        raise FileExistsError('Existing output differs; it will not be overwritten')
    parts = index['parts']
    expected_offset = 0
    for number, part in enumerate(parts):
        if part['index'] != number or part['offset'] != expected_offset or part['length'] <= 0:
            raise ValueError('Discontinuous checkpoint parts')
        if len(part['assets']) != 1:
            raise ValueError('Expected one transport asset per part')
        asset = part['assets'][0]
        name = asset['name']
        if Path(name).name != name or '\\' in name:
            raise ValueError('Unsafe asset name')
        path = index_path.parent / name
        if path.is_symlink() or path.resolve().parent != index_path.parent.resolve():
            raise ValueError('Asset escaped download directory')
        if path.stat().st_size != asset['bytes'] or digest_file(path) != asset['sha256']:
            raise ValueError('Downloaded asset checksum mismatch')
        expected_offset += part['length']
    if expected_offset != index['checkpoint_bytes']:
        raise ValueError('Checkpoint size mismatch')
    temporary = output.with_name(output.name + '.restore-partial')
    checksum = hashlib.sha256()
    # Never remove or overwrite an earlier partial restore without inspection.
    with temporary.open('xb') as out:
        for part in parts:
            part_hash = hashlib.sha256()
            part_size = 0
            for block in decoded_blocks(index_path.parent / part['assets'][0]['name'], part.get('encoding', 'raw')):
                out.write(block)
                checksum.update(block)
                part_hash.update(block)
                part_size += len(block)
            if part_size != part['length'] or ('decoded_sha256' in part and part_hash.hexdigest() != part['decoded_sha256']):
                raise ValueError('Decoded part checksum mismatch; partial retained')
        if out.tell() != index['checkpoint_bytes'] or checksum.hexdigest() != index['checkpoint_sha256']:
            raise ValueError('Full checkpoint checksum mismatch; partial retained')
    os.link(temporary, output)  # Exclusive publication; never overwrite an existing destination.
    temporary.unlink()
    return {'verified': True, 'output': str(output), 'sha256': checksum.hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(restore_checkpoint(args.index, args.output), indent=2))
