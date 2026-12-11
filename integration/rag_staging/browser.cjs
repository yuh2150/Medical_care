const {chromium}=require('../../.cache/browser-e2e/node_modules/playwright');
const fs=require('node:fs');
const path=require('node:path');
const runtime=path.resolve(__dirname,'../../.cache/rag-staging');
const values=Object.fromEntries(fs.readFileSync(path.join(runtime,'runtime.env'),'utf8').split(/\r?\n/).filter(x=>x.includes('=')).map(x=>[x.slice(0,x.indexOf('=')),x.slice(x.indexOf('=')+1)]));
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true});
 const page=await browser.newPage({viewport:{width:1600,height:1300}});
 try {
  await page.goto('http://127.0.0.1:13301/login');
  await page.locator('input[name=user]').fill('staging-admin');
  await page.locator('input[name=password]').fill(values.GRAFANA_PASSWORD);
  await page.getByRole('button',{name:'Log in',exact:true}).click();
  await page.waitForURL(url=>!url.pathname.includes('/login'));
  const query=page.waitForResponse(r=>r.url().includes('/api/ds/query')&&r.request().method()==='POST');
  await page.goto('http://127.0.0.1:13301/d/rag-airflow-staging?orgId=1&refresh=5s');
  const response=await query;
  if(response.status()!==200) throw new Error('Grafana data query failed');
  await page.getByText('RAG and Airflow staging',{exact:true}).first().waitFor();
  await page.getByText('Airflow batch task logs',{exact:true}).first().waitFor();
  await page.screenshot({path:path.join(runtime,'grafana-staging.png'),fullPage:true});
  console.log('Grafana browser login, dashboard and data query verified; screenshot saved.');
 } finally {await browser.close();}
})().catch(e=>{console.error(e.message);process.exitCode=1;});
