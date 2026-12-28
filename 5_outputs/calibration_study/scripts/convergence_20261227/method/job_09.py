exec(open(O+"relax.inc").read()); RX={}
print("control: chain 5 (state 2) swap 3-4 -> state 1"); RX["c"]=swap_run(5,999,(2,3),1)
