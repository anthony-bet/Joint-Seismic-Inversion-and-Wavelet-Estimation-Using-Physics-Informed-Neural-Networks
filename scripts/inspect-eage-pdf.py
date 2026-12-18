"""Inspect embedded PDF content/font maps with the standard library, read-only."""
from pathlib import Path
import re
import zlib

pdf = Path('papers/EAGE_SeismicInversion_BLI4D.pdf').read_bytes()
objects = {int(m[1]): m[3] for m in re.finditer(rb'(\d+)\s+(\d+)\s+obj\b(.*?)endobj', pdf, re.S)}
for body in list(objects.values()):
    if not re.search(rb'/Type\s*/ObjStm\b', body):
        continue
    raw = re.search(rb'stream\r?\n(.*?)\r?\nendstream', body, re.S)[1]
    data = zlib.decompress(raw)
    first = int(re.search(rb'/First\s+(\d+)', body)[1])
    numbers = list(map(int, data[:first].split()))
    for i in range(0, len(numbers), 2):
        end = first+numbers[i+3] if i+3 < len(numbers) else len(data)
        objects[numbers[i]] = data[first+numbers[i+1]:end]
def stream(number):
    body = objects[number]
    match = re.search(rb'stream\r?\n(.*?)\r?\nendstream', body, re.S)
    raw = match[1]
    return zlib.decompress(raw) if b'/FlateDecode' in body[:match.start()] else raw


fonts = {}
for name, number in re.findall(rb'/(F\d+)\s+(\d+)\s+0\s+R', objects[162]):
    body = objects[int(number)]
    cmap = stream(int(re.search(rb'/ToUnicode\s+(\d+)\s+0\s+R', body)[1]))
    mapping = {}
    for block in re.findall(rb'beginbfchar(.*?)endbfchar', cmap, re.S):
        for key, value in re.findall(rb'<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>', block):
            mapping[int(key,16)] = bytes.fromhex(value.decode()).decode('utf-16-be')
    for block in re.findall(rb'beginbfrange(.*?)endbfrange', cmap, re.S):
        for start, stop, base in re.findall(rb'<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>', block):
            for code in range(int(start,16), int(stop,16)+1):
                value = int(base,16)+code-int(start,16)
                mapping[code] = value.to_bytes(len(base)//2,'big').decode('utf-16-be')
    fonts[name] = mapping


literal = rb'\((?:\\[0-7]{1,3}|\\.|[^\\()])*\)'
def text_string(token, font):
    data = token[1:-1]
    def unescape(match):
        part = match[1]
        if all(48 <= b <= 55 for b in part):
            return bytes([int(part,8)])
        return {b'n':b'\n', b'r':b'\r', b't':b'\t', b'b':b'\b', b'f':b'\f'}.get(part, part)
    data = re.sub(rb'\\([0-7]{1,3}|.)', unescape, data, flags=re.S)
    return ''.join(fonts[font].get(b, chr(b)) for b in data)


tokens = re.compile(rb'/(F\d+)\s+[\d.]+\s+Tf|\[(.*?)\]TJ|([-\d.]+)\s+([-\d.]+)\s+Td', re.S)
lines, current = [], b'F112'
for match in tokens.finditer(stream(2)):
    if match[1]:
        current = match[1]
    elif match[2] is not None:
        for part in re.finditer(literal+rb'|[-+]?\d+(?:\.\d+)?', match[2]):
            token = part[0]
            if token.startswith(b'('):
                lines.append(text_string(token, current))
            elif float(token) <= -150:
                lines.append(' ')
    elif float(match[4]) < -5:
        lines.append('\n')
decoded = ''.join(lines)
output = Path('runs/eage_eq5_review_20261105')
output.mkdir(parents=True, exist_ok=True)
(output/'page2_extracted.txt').write_text(decoded, encoding='utf-8')
start = decoded.find('Assuming that the monitor')
end = decoded.find('Assuming two seismic time-lapses')
print(decoded[start:end].encode('ascii', errors='backslashreplace').decode())
