for c in '[[0.35,3.2,0.35],[1.0,7.0,0.16]]' '[[0.5,3.5,0.3],[1.0,7.2,0.14]]' '[[0.45,2.8,0.4],[1.0,6.5,0.15]]' '[[0.6,3.8,0.25],[1.0,7.5,0.13]]' '[[0.4,3.0,0.3],[0.3,5.0,0.2],[1.0,7.4,0.13]]' '[[0.82,4.8,0.30],[0.18,9.6,0.25]]'; do
TILT=0 OMP_NUM_THREADS=1 python shape_screen.py check "$c" | python -c "import json,sys; r=json.load(sys.stdin); print(r['comps'], 'score %.2f med %.2f q95 %.2f slope %.3f curv %.3f'%(r['score'],r['median'],r['q95'],r['slope'],r['curv']), r['unimodal'], r['miss'])" &
done; wait
