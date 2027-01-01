// npm install && npm run build  ->  ../index.html
import fs from 'fs'; import zlib from 'zlib'; import * as es from 'esbuild';
const d=import.meta.dirname,[entry='film',out='../index.html']=process.argv.slice(2);
const js=(await es.build({entryPoints:[`${d}/src/${entry}.js`],bundle:true,minify:true,format:'esm',write:false,target:'es2022',legalComments:'none'})).outputFiles[0].text.replaceAll('</script','<\\/script');
let tags=''; for(const f of fs.readdirSync(d+'/assets').sort()){ const gz=/\.(bin|json)$/.test(f); let b=fs.readFileSync(`${d}/assets/${f}`); if(gz)b=zlib.gzipSync(b,{level:9}); tags+=`<script type="text/plain" data-asset="${f}"${gz?' data-gz="1"':''}>${b.toString('base64')}</script>\n`; }
const tpl=fs.existsSync(`${d}/src/${entry}.html`)?fs.readFileSync(`${d}/src/${entry}.html`,'utf8'):'<!doctype html><meta charset=utf-8><style>body{margin:0;background:#000;overflow:hidden}</style>%ASSETS%<script type=module>%JS%</script>';
const fonts={}; for(const [k,p] of [['F_REG','old-standard-tt/files/old-standard-tt-latin-400-normal'],['F_IT','old-standard-tt/files/old-standard-tt-latin-400-italic'],['F_TYPE','special-elite/files/special-elite-latin-400-normal']]) fonts[k]=fs.readFileSync(`${d}/node_modules/@fontsource/${p}.woff2`).toString('base64');
let h=tpl.replace('%ESSAY%',()=>fs.readFileSync(d+'/src/essay.html','utf8')); for(const k in fonts)h=h.replaceAll(`%${k}%`,()=>fonts[k]); h=h.replace('%ASSETS%',()=>tags).replace('%JS%',()=>js); fs.writeFileSync(`${d}/${out}`,h); console.log(out,(h.length/1048576).toFixed(1)+' MB');
