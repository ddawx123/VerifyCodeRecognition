"""Offline extractor for challenge payloads saved under captcha_inspection/.

Fetch JSON with the approved local inspection workflow, then run this script to
write decoded image assets and a compact metadata summary without printing the
base64 payloads.
"""
import base64
import json
import os
import re
import struct

HERE = os.path.dirname(__file__)
CODES = ('slide', 'rotate', 'text')


def image_size(data):
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        return struct.unpack('>II', data[16:24])
    if data[:2] == b'\xff\xd8':
        i = 2
        while i < len(data):
            if data[i] != 0xff:
                i += 1
                continue
            marker = data[i + 1]
            i += 2
            if marker in (0xd8, 0xd9) or 0xd0 <= marker <= 0xd7:
                continue
            length = struct.unpack('>H', data[i:i + 2])[0]
            if marker in (0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7,
                          0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf):
                height, width = struct.unpack('>HH', data[i + 3:i + 7])
                return width, height
            i += length
    return None


def save_image(name, uri):
    match = re.match(r'data:image/([^;]+);base64,(.*)', uri, re.S)
    if not match:
        return None
    ext, encoded = match.groups()
    ext = {'jpeg': 'jpg'}.get(ext, ext)
    data = base64.b64decode(encoded)
    filename = name + '.' + ext
    with open(os.path.join(HERE, filename), 'wb') as stream:
        stream.write(data)
    return {'file': filename, 'bytes': len(data), 'size': image_size(data)}


summary = {}
for code in CODES:
    with open(os.path.join(HERE, code + '.json')) as stream:
        document = json.load(stream)
    payload = document['payload']
    record = {'captcha_type': document.get('captcha_type'),
              'hint': payload.get('hint')}
    for key, value in payload.items():
        if isinstance(value, str) and value.startswith('data:image/'):
            record[key] = save_image(code + '_' + key, value)
        elif key != 'hint':
            record[key] = value
    summary[code] = record

with open(os.path.join(HERE, 'sample_summary.json'), 'w') as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2))
