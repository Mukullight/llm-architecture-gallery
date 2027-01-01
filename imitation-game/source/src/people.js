// Characters: decode packed meshes, build skeleton, shade skin/cloth/hair, pose with IK.
import * as T from 'three';
const V=(x=0,y=0,z=0)=>new T.Vector3(x,y,z), Q=()=>new T.Quaternion();
export const A={}; // name -> bytes
export async function loadAssets(progress){
  const els=[...document.querySelectorAll('script[data-asset]')]; let k=0;
  for(const el of els){
    const b=atob(el.textContent.trim()),u=new Uint8Array(b.length); for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);
    let d=u; if(el.dataset.gz){ d=new Uint8Array(await new Response(new Blob([u]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()); }
    A[el.dataset.asset]=d; el.remove(); progress?.(++k/els.length); await new Promise(r=>setTimeout(r));
  }
}
const texCache={};
export async function tex(name,{srgb=true,repeat=false,aniso=8}={}){
  if(texCache[name])return texCache[name];
  const mime=name.endsWith('.jpg')?'image/jpeg':'image/webp';
  const bmp=await createImageBitmap(new Blob([A[name]],{type:mime}),{imageOrientation:'flipY',premultiplyAlpha:'none',colorSpaceConversion:'none'});
  const t=new T.Texture(bmp); t.flipY=false; t.colorSpace=srgb?T.SRGBColorSpace:T.NoColorSpace; t.anisotropy=aniso;
  if(repeat)t.wrapS=t.wrapT=T.RepeatWrapping; t.generateMipmaps=true; t.minFilter=T.LinearMipmapLinearFilter; t.needsUpdate=true; return texCache[name]=t;
}
// -------- materials
export function skinMaterial(map,pores,lip=0){
  const m=new T.MeshPhysicalMaterial({map,bumpMap:map,bumpScale:1,roughness:.52,ior:1.42,specularIntensity:.9,envMapIntensity:.8});
  m.onBeforeCompile=s=>{
    s.uniforms.poreMap={value:pores}; s.uniforms.lip={value:lip}; 
    s.fragmentShader=s.fragmentShader.replace('#include <bumpmap_pars_fragment>',`
      uniform sampler2D bumpMap; uniform float bumpScale; uniform sampler2D poreMap; uniform float lip;
      float skinH(vec2 uv){ float hd=step(.62,uv.x)*step(.14,uv.y)*step(uv.y,.86); return texture2D(bumpMap,uv).g*mix(.0007,.0015,hd) + (texture2D(poreMap,uv*17.).r*.00036 + texture2D(poreMap,uv*41.).r*.00015)*mix(.22,1.,hd); }
      vec2 dHdxy_fwd(){ vec2 dx=dFdx(vBumpMapUv),dy=dFdy(vBumpMapUv); float h=skinH(vBumpMapUv); return vec2(skinH(vBumpMapUv+dx)-h,skinH(vBumpMapUv+dy)-h); }
      vec3 perturbNormalArb(vec3 p,vec3 n,vec2 d,float f){ vec3 sx=dFdx(p),sy=dFdy(p),r1=cross(sy,n),r2=cross(n,sx); float det=dot(sx,r1)*f; vec3 g=sign(det)*(d.x*r1+d.y*r2); return normalize(abs(det)*n-g); }`)
    .replace('#include <roughnessmap_fragment>',`float roughnessFactor=roughness; { vec3 c=diffuseColor.rgb; float gy=dot(c,vec3(.25,.6,.15)); float red=clamp((c.r-c.g*1.9)*2.2,0.,1.); c=mix(c,vec3(gy),.5); diffuseColor.rgb=mix(c,c*vec3(.34,.3,.3),red*lip); roughnessFactor=mix(roughnessFactor,.3,red)+(texture2D(poreMap,vMapUv*17.).r-.5)*.16; }`)
    .replace('#include <lights_physical_pars_fragment>',T.ShaderChunk.lights_physical_pars_fragment.replace('vec3 irradiance = dotNL * directLight.color;',`
      float rawNL=dot(geometryNormal,directLight.direction); vec3 wr=vec3(.2,.15,.12); vec3 sss=clamp((rawNL+wr)/((1.+wr)*(1.+wr)),0.,1.);
      vec3 irradiance=dotNL*directLight.color;`).replace('reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );','reflectedLight.directDiffuse += sss*directLight.color*BRDF_Lambert(material.diffuseColor);'));
  }; return m;
}
export function clothMaterial(map,twill,{tint=0xffffff,rep=60,rough=.88}={}){
  const m=new T.MeshPhysicalMaterial({map,color:tint,roughness:rough,sheen:.5,sheenRoughness:.6,sheenColor:new T.Color(.26,.26,.29),envMapIntensity:.5,side:T.DoubleSide});
  m.onBeforeCompile=s=>{ s.uniforms.twill={value:twill}; s.fragmentShader=s.fragmentShader.replace('#include <map_pars_fragment>','#include <map_pars_fragment>\nuniform sampler2D twill;').replace('#include <map_fragment>',`#include <map_fragment>\n diffuseColor.rgb*=.62+.75*texture2D(twill,vMapUv*${rep.toFixed(1)}).r;`); };
  return m;
}
const TYPES={u2:Uint16Array,i2:Int16Array,i1:Int8Array,u1:Uint8Array};
function geo(m,bin){
  const rd=(r,C)=>new C(bin.buffer,bin.byteOffset+r[0],r[1]), g=new T.BufferGeometry(), n=m.n;
  const p=rd(m.pos,Uint16Array),P=new Float32Array(n*3); for(let i=0;i<n*3;i++)P[i]=p[i]/65535*m.sc[i%3]+m.lo[i%3];
  const u=rd(m.uv,Uint16Array),U=new Float32Array(n*2); for(let i=0;i<n*2;i++)U[i]=u[i]/65535*m.uvs[i%2]+m.uvlo[i%2];
  const nn=rd(m.nor,Int8Array),N=new Float32Array(n*3); for(let i=0;i<n*3;i++)N[i]=nn[i]/127;
  g.setAttribute('position',new T.BufferAttribute(P,3)); g.setAttribute('normal',new T.BufferAttribute(N,3)); g.setAttribute('uv',new T.BufferAttribute(U,2));
  g.setAttribute('skinIndex',new T.BufferAttribute(rd(m.si,Uint8Array).slice(),4)); const sw=rd(m.sw,Uint8Array),SW=new Float32Array(n*4); for(let i=0;i<n;i++){const q=sw[i*4]+sw[i*4+1]+sw[i*4+2]+sw[i*4+3]||1;for(let c=0;c<4;c++)SW[i*4+c]=sw[i*4+c]/q;} g.setAttribute('skinWeight',new T.BufferAttribute(SW,4));
  g.setIndex(new T.BufferAttribute(rd(m.idx,n<65536?Uint16Array:Uint32Array).slice(),1));
  const names=Object.keys(m.morph); if(names.length){ g.morphAttributes.position=[];g.morphAttributes.normal=[];g.morphTargetsRelative=true;
    for(const k of names){ const o=m.morph[k],I=rd(o.i,n<65536?Uint16Array:Uint32Array),D=rd(o.d,Int16Array),DN=rd(o.n,Int8Array),a=new Float32Array(n*3),b=new Float32Array(n*3);
      for(let i=0;i<I.length;i++)for(let c=0;c<3;c++){a[I[i]*3+c]=D[i*3+c]/32767*o.q;b[I[i]*3+c]=DN[i*3+c]/127*2;}
      g.morphAttributes.position.push(new T.BufferAttribute(a,3)); g.morphAttributes.normal.push(new T.BufferAttribute(b,3)); } }
  g.userData.morphs=names; return g;
}
const frame=(d,n)=>{ const x=d.clone().normalize(),z=n.clone().addScaledVector(x,-n.dot(x)).normalize(),y=z.clone().cross(x); return new T.Matrix4().makeBasis(x,y,z); };
const rotBetween=(d0,n0,d1,n1)=>Q().setFromRotationMatrix(frame(d1,n1).multiply(frame(d0,n0).transpose()));
export class Person{
  constructor(k){ this.k=k; }
  async load(){
    const k=this.k, def=JSON.parse(new TextDecoder().decode(A[k+'.json']))[0], bin=A[k+'.bin']; this.def=def;
    this.root=new T.Group(); this.J={}; this.b={}; const list=[];
    for(const [n,p,x,y,z] of def.bones){ const b=new T.Bone(); b.name=n; this.J[n]=V(x,y,z); this.b[n]=b; list.push(b);
      if(p<0){b.position.set(x,y,z);this.root.add(b);} else {const pn=def.bones[p][0]; b.position.copy(this.J[n]).sub(this.J[pn]); this.b[pn].add(b);} }
    this.hip0=this.b.root.position.clone();
    this.tail=Object.fromEntries(Object.entries(def.tails).map(([n,a])=>[n,V(...a)]));
    this.root.updateMatrixWorld(true); this.skel=new T.Skeleton(list);
    const pores=await tex('pores.webp',{srgb:false,repeat:true}),twill=await tex('twill.webp',{srgb:false,repeat:true});
    const M={ body:skinMaterial(await tex(`skin${k}.jpg`),pores,k==='B'?.85:0),
      suit:clothMaterial(await tex(`suit${k}.jpg`),twill,{tint:{A:0xb9bccb,B:0xffffff,C:0xd8cfc4}[k]}),
      teeth:new T.MeshPhysicalMaterial({map:await tex('teeth.jpg'),roughness:.35,color:0xbbaa99}),
      eyes:new T.MeshPhysicalMaterial({map:await tex(`eye${k}.webp`),alphaTest:.5,roughness:.35,envMapIntensity:.6,color:0xe2ded8}),
      shoes:new T.MeshPhysicalMaterial({map:await tex('shoes.jpg'),color:0x4a4440,roughness:.4}) };
    const card=(map,o={})=>new T.MeshPhysicalMaterial({map,side:T.DoubleSide,roughness:.5,...o});
    const hc={A:0x332c27,B:0x5a4b41,C:0x9a958e}[k], hm=await tex(`hair${k}.webp`);
    M.hair=card(hm,{color:hc,alphaTest:.55,roughness:.42,specularIntensity:.75,sheen:.5,sheenRoughness:.35,sheenColor:new T.Color(.5,.42,.36),bumpMap:hm,bumpScale:1.2});
    M.brows=card(await tex(`brow${k}.webp`),{color:hc,transparent:true,depthWrite:false,alphaTest:.02}); M.lashes=card(await tex('lashes.webp'),{color:0x0a0806,transparent:true,depthWrite:false,alphaTest:.02});
    if(k==='C'){ M.hat=clothMaterial(await tex('hat.jpg'),twill,{rep:30,tint:0x8d8a88}); M.glasses=new T.MeshPhysicalMaterial({map:await tex('glasses.webp'),color:0x3a3330,transparent:true,metalness:.4,roughness:.12,envMapIntensity:1.5}); }
    this.m={}; this.mat=M;
    for(const d of def.meshes){ const g=geo(d,bin),me=new T.SkinnedMesh(g,M[d.name]); me.name=d.name; me.bind(this.skel,new T.Matrix4()); me.frustumCulled=false;
      me.castShadow=!['brows','lashes','eyes','teeth'].includes(d.name); me.receiveShadow=true; if(['glasses'].includes(d.name))me.castShadow=false; if(d.name==='hair')me.customDepthMaterial=new T.MeshDepthMaterial({depthPacking:T.RGBADepthPacking,map:hm,alphaTest:.5,side:T.DoubleSide});
      this.root.add(me); this.m[d.name]=me;
      if(d.name==='body'){ // shadows come from a twin without facial morphs: same silhouette, far cheaper
        const sg=new T.BufferGeometry(); for(const k of['position','normal','uv','skinIndex','skinWeight'])sg.setAttribute(k,g.attributes[k]); sg.setIndex(g.index); me.castShadow=false; const tw=new T.SkinnedMesh(sg,new T.MeshBasicMaterial({colorWrite:false,depthWrite:false})); tw.bind(this.skel,new T.Matrix4()); tw.frustumCulled=false; tw.castShadow=true; this.root.add(tw); }
      if(d.name==='hair'||d.name==='eyes'){ const m2=d.name==='hair'?M.hair.clone():new T.MeshPhysicalMaterial({color:0,roughness:.06,transparent:true,blending:T.AdditiveBlending,depthWrite:false,envMapIntensity:1.2,specularIntensity:1});
        if(d.name==='hair')Object.assign(m2,{transparent:true,depthWrite:false,alphaTest:.02}); const x=new T.SkinnedMesh(g,m2); x.bind(this.skel,new T.Matrix4()); x.frustumCulled=false; x.receiveShadow=true; x.renderOrder=2; me.add(x); } }
    // rest measurements
    this.hand={}; for(const s of 'LR'){ const J=n=>this.J[`${n}.${s}`]; const fwd=J('finger3-1').clone().sub(J('wrist')).normalize(), ac=J('finger5-1').clone().sub(J('finger2-1')).normalize();
      const sg=s==='L'?-1:1; const up=ac.clone().cross(fwd).multiplyScalar(sg).normalize(); this.hand[s]={fwd,across:ac,up,sg}; }
    return this;
  }
  reset(){ for(const n in this.b)this.b[n].quaternion.identity(); this.b.root.position.copy(this.hip0); }
  rot(n,x=0,y=0,z=0){ this.b[n].quaternion.setFromEuler(new T.Euler(x,y,z,'YXZ')); return this; }
  face(o){ for(const n in this.m){ const me=this.m[n],ms=me.geometry.userData.morphs; for(let i=0;i<ms.length;i++)me.morphTargetInfluences[i]=o[ms[i]]??0; } }
  // head & spine: angles in radians, +yaw = to character's left
  head(yaw,pitch,roll=0){ const f=[.16,.16,.2,.48]; ['neck01','neck02','neck03','head'].forEach((n,i)=>this.rot(n,pitch*f[i],yaw*f[i],roll*f[i])); }
  spine(lean,twist=0,side=0){ for(const n of['spine05','spine04','spine03','spine02','spine01'])this.rot(n,lean/5,twist/5,side/5); }
  eyes(yaw,pitch){ this.rot('eye.L',pitch,yaw); this.rot('eye.R',pitch,yaw); }
  sit(h,knee=1.5,spread=.1){ this.b.root.position.y=this.hip0.y+h; for(const s of 'LR'){ const g=s==='L'?1:-1; this.rot('upperleg01.'+s,-1.5,0,0); this.b['upperleg01.'+s].quaternion.premultiply(Q().setFromAxisAngle(V(0,1,0),g*spread)); this.rot('lowerleg01.'+s,knee); this.rot('foot.'+s,0);} }
  // all targets in root-local space
  arm(s,target,{pole,fwd,up,curl=.35,spread=0,fingers=null,clav=0}){
    const b=n=>this.b[`${n}.${s}`],J=n=>this.J[`${n}.${s}`],g=s==='L'?1:-1;
    this.rot('clavicle.'+s,0,clav*.3*g,clav*g); this.rot('shoulder01.'+s); for(let pass=0;pass<2;pass++){ this.root.updateWorldMatrix(true,false);
    const inv=this.root.matrixWorld.clone().invert(); b('shoulder01').updateWorldMatrix(true,false);
    const pm=inv.clone().multiply(b('shoulder01').matrixWorld), Pq=Q(); pm.decompose(V(),Pq,V());
    const S=b('upperarm01').position.clone().applyMatrix4(pm), u0=J('lowerarm01').clone().sub(J('upperarm01')), f0=J('wrist').clone().sub(J('lowerarm01'));
    const a=u0.length(),c=f0.length(),d=target.clone().sub(S); let L=Math.min(d.length(),(a+c)*.995); d.normalize();
    const cosA=(a*a+L*L-c*c)/(2*a*L), pl=pole.clone().addScaledVector(d,-pole.dot(d)).normalize();
    const E=S.clone().addScaledVector(d,a*cosA).addScaledVector(pl,a*Math.sqrt(Math.max(0,1-cosA*cosA))), W=S.clone().addScaledVector(d,L);
    const u1=E.clone().sub(S),f1=W.clone().sub(E); let n0=u0.clone().cross(f0),n1=u1.clone().cross(f1); 
    const qU=rotBetween(u0,n0,u1,n1), qF=rotBetween(f0,n0,f1,n1);
    if(!pass){ b('clavicle').updateWorldMatrix(true,false); const Cq=Q(); inv.clone().multiply(b('clavicle').matrixWorld).decompose(V(),Cq,V()); b('shoulder01').quaternion.slerpQuaternions(Q(),Cq.invert().multiply(qU),.16); continue; }
    b('upperarm01').quaternion.copy(Pq.clone().invert().multiply(qU)); b('upperarm02').quaternion.identity();
    const H=this.hand[s], qH=rotBetween(H.fwd,H.up,fwd,up);
    // distribute the forearm twist
    const rel=qF.clone().invert().multiply(qH), ax=f0.clone().normalize(), dt=rel.x*ax.x+rel.y*ax.y+rel.z*ax.z; let tw=2*Math.atan2(dt,rel.w); if(tw>Math.PI)tw-=2*Math.PI; if(tw<-Math.PI)tw+=2*Math.PI;
    const t1=Q().setFromAxisAngle(ax,tw*.3),t2=Q().setFromAxisAngle(ax,tw*.45);
    b('lowerarm01').quaternion.copy(qU.clone().invert().multiply(qF).multiply(t1)); b('lowerarm02').quaternion.copy(t2);
    b('wrist').quaternion.copy(qF.clone().multiply(t1).multiply(t2).invert().multiply(qH));
    for(let i=1;i<5;i++)this.rot(`metacarpal${i}.${s}`);
    const axis=H.across.clone().multiplyScalar(g);
    for(let i=2;i<=5;i++){ const k=(fingers?.[i-2]??curl); const sp=(i-3.4)*spread; 
      b(`finger${i}-1`).quaternion.setFromAxisAngle(axis,k*.75).premultiply(Q().setFromAxisAngle(H.up,sp*g)); b(`finger${i}-2`).quaternion.setFromAxisAngle(axis,k*1.05); b(`finger${i}-3`).quaternion.setFromAxisAngle(axis,k*.6); }
    const th=this.thumb??.25; const tax=H.fwd.clone(); b('finger1-1').quaternion.setFromAxisAngle(tax,g*th*.5); b('finger1-2').quaternion.setFromAxisAngle(H.up,g*th*.5); b('finger1-3').quaternion.setFromAxisAngle(H.up,g*th*.7); }
  }
}
