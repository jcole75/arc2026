#!/usr/bin/env python3
# Poll vast.ai every 10 min for a 4x L4 offer suitable for the Flash-Next feasibility run; write L4X4_OFFER_C21 and exit.
import json,urllib.request,urllib.parse,re,time
k=re.search(r'^VAST_API_KEY=(.*)$',open('/home/jcole75/arc2026/.env').read(),re.M).group(1).strip().strip('"\'')
H={'Authorization':'Bearer '+k,'Accept':'application/json'}
q={"gpu_name":{"eq":"L4"},"num_gpus":{"eq":4},"rentable":{"eq":True},"order":[["dph_total","asc"]],"type":"on-demand","limit":20}
while True:
    try:
        o=json.load(urllib.request.urlopen(urllib.request.Request('https://console.vast.ai/api/v0/bundles/?q='+urllib.parse.quote(json.dumps(q)),headers=H),timeout=60)).get('offers',[])
        good=[x for x in o if x.get('disk_space',0)>=100 and x.get('cpu_ram',0)/1024>=60 and x.get('reliability2',0)>=0.95 and x.get('inet_down',0)>=500 and x['dph_total']<=1.6]
        print(time.strftime('%m-%d %H:%M'),'offers',len(o),'suitable',[(x['id'],round(x['dph_total'],2),x.get('geolocation')) for x in good],flush=True)
        if good:
            b=min(good,key=lambda x:x['dph_total']); print('L4X4_OFFER_C21',b['id'],round(b['dph_total'],2),b.get('geolocation'),'disk',round(b.get('disk_space',0)),'ram',round(b.get('cpu_ram',0)/1024),flush=True); break
    except Exception as e: print(time.strftime('%m-%d %H:%M'),'poll error',str(e)[:80],flush=True)
    time.sleep(600)
