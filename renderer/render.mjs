// Renders a batch of PersonalityCard clips: `node render.mjs plan.json`.
//
// plan.json: { "imagesDir": "/abs/dir", "concurrency": null | number,
//              "gl": optional Chromium GL ("angle" on the GPU worker), "hardwareAcceleration": optional,
//              "items": [{ "image": "1.1.jpg", "props": { name, years, ... }, "output": "/abs/1.1.mp4" }] }
//
// The project is bundled and Chrome is opened once per batch. Images are served from
// imagesDir over a local HTTP server, so jobs never share files in public/.
// Prints "PROGRESS render <done>/<total>" after every clip; a failed clip is reported
// ("FAILED <output> <reason>") and the batch goes on. Existing outputs are skipped.
// Failed clips get one more try at the end in a fresh browser ("RETRY <output>"): on a busy machine a tab
// that never answered or a killed compositor is not the clip's fault (28.11: 2 of 23 cards, 3 runs of 4).

import { createReadStream, existsSync, readFileSync, renameSync } from "node:fs";
import { createServer } from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { bundle } from "@remotion/bundler";
import { openBrowser, renderMedia, selectComposition } from "@remotion/renderer";
import { enableTailwind } from "@remotion/tailwind-v4";

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const COMPOSITION = "PersonalityCard";

const plan = JSON.parse(readFileSync(process.argv[2], "utf-8"));
const imagesDir = path.resolve(plan.imagesDir);

const server = createServer((req, res) => {
  const file = path.join(imagesDir, decodeURIComponent(new URL(req.url, "http://x").pathname));
  if (!file.startsWith(imagesDir + path.sep) || !existsSync(file)) {
    res.writeHead(404).end();
    return;
  }
  res.writeHead(200, { "Content-Type": "image/jpeg", "Access-Control-Allow-Origin": "*" });
  createReadStream(file).pipe(res);
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const imageBase = `http://127.0.0.1:${server.address().port}/`;

const todo = plan.items.filter((item) => !existsSync(item.output));
let done = plan.items.length - todo.length;
console.log(`PROGRESS render ${done}/${plan.items.length}`);

let browser;
let serveUrl;
const chromiumOptions = plan.gl ? { gl: plan.gl } : undefined;
const newBrowser = () => openBrowser("chrome", chromiumOptions ? { chromiumOptions } : {});

async function renderOne(item) {
  const inputProps = { ...item.props, image: imageBase + encodeURIComponent(item.image) };
  const partial = item.output.replace(/\.mp4$/, ".part.mp4");
  const composition = await selectComposition({ serveUrl, id: COMPOSITION, inputProps, puppeteerInstance: browser });
  await renderMedia({
    composition,
    serveUrl,
    codec: "h264",
    imageFormat: "jpeg",
    inputProps,
    outputLocation: partial,
    puppeteerInstance: browser,
    concurrency: plan.concurrency ?? null,
    overwrite: true,
    ...(chromiumOptions ? { chromiumOptions } : {}),
    ...(plan.hardwareAcceleration ? { hardwareAcceleration: plan.hardwareAcceleration } : {}),
  });
  renameSync(partial, item.output);
}

const reason = (error) => String(error?.message ?? error).split("\n")[0];

try {
  if (todo.length) {
    serveUrl = await bundle({
      entryPoint: path.join(ROOT, "src/index.ts"),
      publicDir: path.join(ROOT, "public"),
      rspack: true,
      bundlerOverride: enableTailwind,
    });
    browser = await newBrowser();
    const failed = [];
    for (const item of todo) {
      try {
        await renderOne(item);
      } catch (error) {
        console.log(`FAILED ${item.output} ${reason(error)}`);
        failed.push(item);
      }
      done += 1;
      console.log(`PROGRESS render ${done}/${plan.items.length}`);
    }
    if (failed.length) {
      await browser.close({ silent: true }).catch(() => {});
      browser = await newBrowser();
      for (const item of failed) {
        console.log(`RETRY ${item.output}`);
        try {
          await renderOne(item);
        } catch (error) {
          console.log(`FAILED ${item.output} ${reason(error)}`);
        }
      }
    }
  }
} finally {
  await browser?.close({ silent: true });
  server.close();
}
