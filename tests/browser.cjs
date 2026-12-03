const assert = require("node:assert/strict");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

(async () => {
  const browser = await chromium.launch({channel: process.env.BROWSER_CHANNEL || undefined});
  try {
    const page = await browser.newPage({viewport:{width:1140,height:1150},offline:true});
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    await page.goto(pathToFileURL(path.resolve(__dirname,"../demo/review-lab.html")).href);
    const text = id => page.locator("#"+id).innerText();
    assert.match(await text("row"),/38556/);
    assert.match(await text("means"),/0.1275[\s\S]*0.1255[\s\S]*0.0974/);
    if (process.env.CAPTURE) await page.screenshot({path:process.env.CAPTURE,fullPage:true});
    // Compare the browser scorer with every stored Python score, including ties.
    assert.equal(await page.evaluate(() => rows.every(r => systems.every(([k]) => {
      const [one,long] = score(r.predictions[k],r.reference);
      return Math.abs(one-r.scores[k].rouge1)<1e-12 && Math.abs(long-r.scores[k].rougeL)<1e-12;
    }))),true);
    await page.fill("#candidate","SYRUP PUMP");
    assert.match(await text("result"),/1.0000.*1.0000/);
    await page.selectOption("#group","audit");
    assert.match(await text("count"),/24 of 512/);
    const download = page.waitForEvent("download");
    await page.click("#save");
    const file = await (await download).path();
    assert.equal(JSON.parse(require("node:fs").readFileSync(file)).examples.length,24);
    await page.click("#next");
    assert.equal(await page.inputValue("#candidate"),"");
    await page.click("#prev");
    await page.selectOption("#metric","rouge1");
    for (const group of ["flag","gpt","t5","tie","base"]) {
      await page.selectOption("#group",group);
      assert.match(await text("count"),/of 512/);
    }
    await page.fill("#search","no-such-review-xyz");
    assert.equal(await page.isVisible("#detail"),false);
    await page.click("#reset");
    await page.fill("#search","38556");
    assert.match(await text("count"),/1 of 512/);
    await page.locator("#cards summary").first().click();
    for (const width of [320,390,768,1140]) {
      await page.setViewportSize({width,height:800});
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth),width);
    }
    assert.deepEqual(errors,[]);
    console.log("Offline explorer checks passed, including all 1,536 prediction pairs.");
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exitCode=1; });
