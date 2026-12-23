#!/usr/bin/env python3
"""Use lab-approved mechanically supported startup. No saved-pose file or homing.
No automatic torque release; goal write may energize some servos.
"""
import time
import numpy as np
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from jacobian_keyboard_session import vec


def main():
    robot=SO101Follower(SO101FollowerConfig(port='/dev/ttyACM0',id='my_follower',use_degrees=True,cameras={},disable_torque_on_disconnect=False))
    b=robot.bus
    b.connect()
    try:
        def raw(reg): return b.sync_read(reg,normalize=False)
        def flags(): return vec(b,'Torque_Enable',True)
        def mode(): return vec(b,'Operating_Mode',True)
        def limits(q):
            lo,hi=raw('Min_Position_Limit'),raw('Max_Position_Limit')
            if not all(0<=lo[k]<=q[k]<=hi[k]<=4095 for k in q): raise RuntimeError('Position outside calibrated limits')
        def delta(q,r): return max(abs(q[k]-r[k]) for k in q)
        t=flags(); print('CALIBRATED:',robot.is_calibrated,'TORQUE:',t,'MODE:',mode(),'POSE:',vec(b))
        if not robot.is_calibrated or not np.all(mode()==0): raise RuntimeError('Calibration or mode not ready')
        limits(raw('Present_Position'))
        if np.all(t==0):
            print('Mechanical support, independent stop, clear workspace, safe approach start verified? Goal write may energize motors. ARM / STOP: ',end='',flush=True)
            if input().strip()!='ARM': return
            q=raw('Present_Position'); limits(q)
            for _ in range(10):
                time.sleep(.1)
                if delta(raw('Present_Position'),q)>3 or not np.all(flags()==0): raise RuntimeError('Arm moved or torque changed before write')
            if not np.all(mode()==0) or not robot.is_calibrated: raise RuntimeError('Mode/calibration changed')
            b.sync_write('Goal_Position',q,normalize=False)
            if raw('Goal_Position')!=q or delta(raw('Present_Position'),q)>3: raise RuntimeError('Goal readback or position changed')
            t=flags()
            if np.all(t==0): b.enable_torque()
            elif not np.all(t==1): raise RuntimeError('Mixed torque state')
            for _ in range(30):
                time.sleep(.1)
                if not np.all(flags()==1) or delta(raw('Present_Position'),q)>3: raise RuntimeError('Initial hold failed')
        elif not np.all(t==1): raise RuntimeError('Mixed torque state')
        hist=[]
        for _ in range(25):
            if not np.all(flags()==1) or not np.all(mode()==0): raise RuntimeError('Torque or mode changed')
            limits(raw('Present_Position'))
            q=vec(b); g=vec(b,'Goal_Position')
            if np.any(abs(q-g)>[.75,1.2,1.,.75,.5,.75]): raise RuntimeError(f'Tracking error: {(q-g).tolist()}')
            hist.append(q.copy()); time.sleep(.2)
        if np.max(np.ptp(hist,axis=0))>.35: raise RuntimeError('Unstable position')
        print('POSE:',hist[-1].tolist(),'TORQUE:',flags().tolist())
        print('PASS: CURRENT POSE READY')
    finally:
        b.disconnect(False)
        print('Port closed; torque may remain active. Follow lab safe parking procedure.')

if __name__=='__main__': main()
