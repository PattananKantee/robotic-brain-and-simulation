# ทดสอบแขนสีขาว: ไป home แล้วเอื้อมไปดันผ้า (IK แบบง่าย). รัน: python arm_demo.py
import mujoco, numpy as np, imageio
m=mujoco.MjModel.from_xml_path("scene.xml"); d=mujoco.MjData(m)
names=["shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper"]
P="w"
jid=[m.joint(f"{P}_{n}").id for n in names]
qa=[m.jnt_qposadr[j] for j in jid]; da=[m.jnt_dofadr[j] for j in jid]
aid=[m.actuator(f"{P}_{n}").id for n in names]
site=m.site(f"{P}_gripperframe").id
lo=m.jnt_range[jid,0]; hi=m.jnt_range[jid,1]
home=np.array([0,-1.2,1.2,0.9,0,0.3])
def ik(target,q0):
    dd=mujoco.MjData(m); q=q0.copy()
    for _ in range(300):
        dd.qpos[:]=d.qpos; dd.qpos[qa]=q; mujoco.mj_kinematics(m,dd); mujoco.mj_comPos(m,dd)
        err=target-dd.site_xpos[site]
        if np.linalg.norm(err)<1e-4: break
        jp=np.zeros((3,m.nv)); mujoco.mj_jacSite(m,dd,jp,None,site)
        Jm=jp[:,da][:, :5]
        dq=Jm.T@np.linalg.solve(Jm@Jm.T+1e-4*np.eye(3),err)
        q[:5]=np.clip(q[:5]+dq,lo[:5],hi[:5])
    return q,np.linalg.norm(err)
d.qpos[qa]=home; d.ctrl[aid]=home
r=mujoco.Renderer(m,432,896); frames=[]; every=66
def run(sec,q):
    d.ctrl[aid]=q
    for _ in range(int(sec/m.opt.timestep)):
        mujoco.mj_step(m,d)
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number>0: raise SystemExit("UNSTABLE")
        if int(round(d.time/m.opt.timestep))%every==0:
            r.update_scene(d,camera="top"); frames.append(r.render().copy())
way=[(-0.02,0.13,0.07),(-0.02,0.13,0.022),(-0.02,0.03,0.022),(-0.02,-0.04,0.022)]
run(1.0,home); c0=d.flexvert_xpos.mean(0).copy()
q=home.copy(); 
for w in way:
    q,e=ik(np.array(w),q); print(w,"ik err %.4f"%e, "q",np.round(q,2))
    run(1.5,q)
    print("  tip",np.round(d.site_xpos[site],3))
print("towel moved",np.round(d.flexvert_xpos.mean(0)-c0,3))
imageio.imwrite("arm_top.png",frames[-1])
r.update_scene(d,camera="side"); imageio.imwrite("arm_side.png",r.render())
imageio.mimsave("arm_push.mp4",frames,fps=30)
