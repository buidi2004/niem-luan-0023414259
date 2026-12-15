async (page) => {
  const outDir = "data/outputs/report_assets";

  const browser = page.context().browser();
  const ctx = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    deviceScaleFactor: 2,
  });
  await ctx.addInitScript(() => {
    try {
      localStorage.setItem("tramchim_e2e_tour_enabled_v1", "0");
    } catch {}
  });

  const p = await ctx.newPage();
  const report = {};

  try {
    await p.goto("http://localhost:5173", { waitUntil: "networkidle", timeout: 45000 });
    await p.waitForSelector(".maplibregl-ctrl-scale", { timeout: 20000 });
    await p.waitForTimeout(2500);

    // Ensure a completed 2025 full-park task is selected if not active already
    const hasStats = await p.locator("text=2855.21").count();
    if (hasStats === 0) {
      const btn25 = p.locator("button", { hasText: "2025-01-01" }).first();
      if (await btn25.count()) {
        await btn25.click();
        await p.waitForTimeout(2500);
      }
    }

    // Align sidebar cleanly so bottom isn't mid-line clipped
    await p.evaluate(() => {
      const sb = Array.from(document.querySelectorAll("div")).find(
        (d) => getComputedStyle(d).position === "absolute" && d.scrollHeight > d.clientHeight && d.clientWidth >= 360 && d.clientWidth <= 450
      );
      if (sb) sb.scrollTop = 0;
    });
    await p.waitForTimeout(800);

    const scaleBox1 = await p.locator(".maplibregl-ctrl-scale").first().boundingBox();
    await p.screenshot({ path: `${outDir}/ui_01_analyze_50m.png` });
    report.ui_01 = { scaleBox: scaleBox1 };

    // --- UI 02: GEE 2.5m + Compare 2 periods ---
    const btn25m = p.locator("button", { hasText: /Bật ảnh (2\.5m|10m)/ }).first();
    if (await btn25m.count()) {
      const txt = await btn25m.innerText();
      if (txt.includes("Bật ảnh")) {
        await btn25m.click();
        await p.waitForTimeout(3000);
        try {
          await p.waitForLoadState("networkidle", { timeout: 15000 });
        } catch {}
      }
    }

    // Scroll down to Compare 2 periods & select 2023-01-01 vs 2025-01-01
    const cmpSelects = p.locator("select").filter({ has: p.locator("option", { hasText: "Gốc:" }) });
    const cmpTargetSelects = p.locator("select").filter({ has: p.locator("option", { hasText: "Đích:" }) });
    if ((await cmpSelects.count()) > 0 && (await cmpTargetSelects.count()) > 0) {
      await cmpSelects.first().selectOption("89a6dbdb-3d16-4cfe-936b-194b6182eadf").catch(() => {});
      await cmpTargetSelects.first().selectOption("087d8dfc-4655-4cc3-a074-683a317cee78").catch(() => {});
      await p.waitForTimeout(400);
      const cmpBtn = p.locator("button", { hasText: "So sánh 2 kỳ" }).first();
      if ((await cmpBtn.count()) > 0 && (await cmpBtn.isEnabled())) {
        await cmpBtn.click();
        await p.waitForTimeout(2500);
      }
    }

    const ui02Layout = await p.evaluate(() => {
      const sb = Array.from(document.querySelectorAll("div")).find(
        (d) => getComputedStyle(d).position === "absolute" && d.scrollHeight > d.clientHeight && d.clientWidth >= 360 && d.clientWidth <= 450
      );
      const hdr = Array.from(document.querySelectorAll("div")).find((d) => d.textContent?.trim() === "So sánh biến động 2 kỳ");
      if (sb && hdr) {
        sb.scrollTop = Math.max(0, hdr.offsetTop - 220);
      }
      const sbRect = sb ? sb.getBoundingClientRect() : null;
      const sels = Array.from(document.querySelectorAll("select")).filter((s) => (s.options[0]?.text || "").includes("Gốc:") || (s.options[0]?.text || "").includes("Đích:"));
      return {
        sbRight: sbRect ? sbRect.right : null,
        selectRects: sels.map((s) => {
          const r = s.getBoundingClientRect();
          return { left: r.left, right: r.right, width: r.width };
        }),
      };
    });
    await p.waitForTimeout(1200);
    await p.screenshot({ path: `${outDir}/ui_02_gee25m_compare.png` });
    report.ui_02 = ui02Layout;

    // --- UI 04: Thesis Live Sync tab with full Word button visible ---
    await p.evaluate(() => {
      const sb = Array.from(document.querySelectorAll("div")).find(
        (d) => getComputedStyle(d).position === "absolute" && d.scrollHeight > d.clientHeight && d.clientWidth >= 360 && d.clientWidth <= 450
      );
      if (sb) sb.scrollTop = 0;
    });
    const thesisTabBtn = p.locator("button", { hasText: /Luận văn & Sơ đồ/ }).first();
    await thesisTabBtn.click();
    await p.waitForTimeout(2200);

    // Wait for Word download link and scroll sidebar so Word button is completely inside viewport (bottom <= 880)
    const docxLink = p.locator('a[href="/api/thesis/nien-luan.docx"]').first();
    await docxLink.waitFor({ state: "visible", timeout: 10000 });
    const ui04Layout = await p.evaluate(() => {
      const sb = Array.from(document.querySelectorAll("div")).find(
        (d) => getComputedStyle(d).position === "absolute" && d.scrollHeight > d.clientHeight && d.clientWidth >= 360 && d.clientWidth <= 450
      );
      const a = document.querySelector('a[href="/api/thesis/nien-luan.docx"]');
      if (sb && a) {
        const aRect = a.getBoundingClientRect();
        const sbRect = sb.getBoundingClientRect();
        // Ensure button bottom sits >= 22px above viewport bottom and well inside sidebar bottom
        if (aRect.bottom > Math.min(875, sbRect.bottom - 10)) {
          sb.scrollTop += Math.ceil(aRect.bottom - Math.min(860, sbRect.bottom - 18));
        }
      }
      const afterRect = a ? a.getBoundingClientRect() : null;
      return { docxRect: afterRect ? { top: afterRect.top, bottom: afterRect.bottom } : null };
    });
    await p.waitForTimeout(800);
    await p.screenshot({ path: `${outDir}/ui_04_thesis_live_sync.png` });
    report.ui_04 = ui04Layout;

    // --- UI 05: Guided Tour E2E Step 1 ---
    await p.evaluate(() => {
      const sb = Array.from(document.querySelectorAll("div")).find(
        (d) => getComputedStyle(d).position === "absolute" && d.scrollHeight > d.clientHeight && d.clientWidth >= 360 && d.clientWidth <= 450
      );
      if (sb) sb.scrollTop = 0;
    });
    const analyzeTabBtn = p.locator("button", { hasText: /Phân tích AI/ }).first();
    await analyzeTabBtn.click();
    await p.waitForTimeout(800);
    const tourBtn = p.locator("button", { hasText: /Hướng dẫn E2E/ }).first();
    await tourBtn.click();
    await p.waitForTimeout(1000);
    const tourText = await p.locator("text=Ensemble+U-Net 4 lớp").count();
    await p.screenshot({ path: `${outDir}/ui_05_guided_tour_e2e.png` });
    report.ui_05 = { matchedUpdatedTourText: tourText };
  } finally {
    await ctx.close();
  }
  return report;
}
