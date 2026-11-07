"""Deterministic ARC contact sheet for the model's native vision encoder."""
import base64
import io
import math

from PIL import Image, ImageDraw, ImageFont

PALETTE=['#000000','#0074D9','#FF4136','#2ECC40','#FFDC00',
         '#AAAAAA','#F012BE','#FF851B','#7FDBFF','#870C25']


def render(task,cell=14):
    margin=18;title=28;gap=28
    panels=[(f'Example {i}: input',p['input'],f'Example {i}: output',p['output'])
            for i,p in enumerate(task['train'])]
    panels += [(f'Test {i}: input',p['input'],'',None) for i,p in enumerate(task['test'])]
    left=max(250,max(len(p[1][0])*cell for p in panels))
    right=max([len(p[3][0])*cell for p in panels if p[3] is not None]+[250])
    width=2*margin+left+gap+right
    heights=[title+max(len(p[1]),len(p[3]) if p[3] else 0)*cell+margin for p in panels]
    image=Image.new('RGB',(max(width,420),sum(heights)+margin),(245,245,245))
    draw=ImageDraw.Draw(image)
    try:font=ImageFont.truetype('DejaVuSans.ttf',14)
    except OSError:font=ImageFont.load_default()
    def grid(g,x,y,label):
        draw.text((x,y),f'{label} ({len(g)} x {len(g[0])})',fill=(20,20,20),font=font)
        y+=title
        for r,row in enumerate(g):
            for c,v in enumerate(row):
                draw.rectangle((x+c*cell,y+r*cell,x+(c+1)*cell-1,y+(r+1)*cell-1),
                               fill=PALETTE[v],outline=(65,65,65))
    y=margin
    for panel,height in zip(panels,heights):
        grid(panel[1],margin,y,panel[0])
        if panel[3] is not None:grid(panel[3],margin+left+gap,y,panel[2])
        y+=height
    return image


def image_part(task):
    out=io.BytesIO();render(task).save(out,format='PNG',optimize=True)
    return {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(out.getvalue()).decode()}}


def message_chars(message):
    """Exclude base64 bytes from context accounting; count approximate image patches."""
    content=message.get('content','')
    if not isinstance(content,list):
        import json
        return len(json.dumps(message))
    total=200
    for part in content:
        if part.get('type')=='text':total+=len(part.get('text',''))
        elif part.get('type')=='image_url':
            try:
                import struct
                data=base64.b64decode(part['image_url']['url'].split(',',1)[1][:44])
                w,h=struct.unpack('>II',data[16:24])
                total+=4*math.ceil(w/32)*math.ceil(h/32)
            except Exception:total+=8000
    return total
