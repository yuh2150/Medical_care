// Install Playwright under .cache/browser-e2e; use an isolated Chrome profile.
const { chromium } = require('../../.cache/browser-e2e/node_modules/playwright');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const runtime = path.resolve(__dirname, '../../.cache/care-staging');
const session = JSON.parse(fs.readFileSync(path.join(runtime, 'browser-session.json')));
const fixture = JSON.parse(fs.readFileSync(path.join(runtime, 'fixtures.json')));

(async () => {
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  const context = await browser.newContext({ viewport: { width: 1440, height: 1100 } });
  const page = await context.newPage();
  const cases = [];
  const failed = [];
  const legacy = [];
  page.on('pageerror', () => failed.push('Browser JavaScript exception'));
  page.on('response', response => {
    if (response.status() >= 500) failed.push(`${response.status()} ${new URL(response.url()).pathname}`);
  });
  page.on('request', request => {
    const pathname = new URL(request.url()).pathname;
    if (pathname !== '/api/v1/assistant/agent/chat' && /\/(chat|upload|predict|transcribe|synthesize)$/.test(pathname)) legacy.push(pathname);
  });
  try {
    await page.goto('http://127.0.0.1:3330/login');
    await page.getByLabel('Email', { exact: true }).fill(session.email);
    await page.getByLabel('Mật khẩu', { exact: true }).fill(session.password);
    await page.getByRole('button', { name: 'Đăng nhập', exact: true }).click();
    await page.waitForURL(url => !url.pathname.endsWith('/login'));
    cases.push('Real browser login through Next and Core');
    await page.goto('http://127.0.0.1:3330/ai-assistant');
    const agent = page.getByRole('region', { name: 'Trợ lý điều phối', exact: true });
    await agent.getByLabel('Nhu cầu khám hoặc triệu chứng').fill('Tìm bác sĩ');
    await agent.getByRole('button', { name: 'Gửi', exact: true }).click();
    await agent.locator('details').first().waitFor();
    await agent.locator('summary').first().click();
    await agent.getByText(fixture.doctorName, { exact: true }).first().waitFor();
    cases.push('Natural doctor search returns real Core results');
    await page.getByRole('combobox', { name: /^Chức năng/ }).selectOption('book_appointment');
    await page.getByRole('combobox', { name: /^Bác sĩ/ }).selectOption(fixture.doctorId);
    await page.getByLabel('Ngày khám', { exact: true }).fill(fixture.date);
    await page.getByRole('button', { name: 'Tìm khung giờ còn trống', exact: true }).click();
    await page.getByRole('combobox', { name: /^Khung giờ/ }).selectOption('09:00-10:00');
    await page.getByLabel('Lý do khám', { exact: true }).fill('Synthetic browser staging acceptance');
    await page.getByRole('checkbox', { name: /^Tôi xác nhận đặt lịch khám/ }).check();
    const staged = page.waitForResponse(r => r.url().endsWith('/assistant/agent/chat') && r.request().method() === 'POST');
    await page.getByRole('button', { name: 'Đặt lịch khám', exact: true }).last().click();
    const preview = await (await staged).json();
    assert.equal(preview.data.requires_confirmation, true);
    cases.push('Booking preview requires explicit confirmation');
    const confirmed = page.waitForResponse(r => r.url().endsWith('/assistant/agent/confirm'));
    await page.getByRole('button', { name: 'Xác nhận thực hiện thông tin ở trên' }).click();
    const receipt = await (await confirmed).json();
    assert.equal(receipt.data.status, 'completed');
    assert.ok(receipt.data.structured_data.id || receipt.data.structured_data._id);
    await page.getByRole('heading', { name: 'Kết quả', exact: true }).waitFor();
    cases.push('Browser confirmation commits a real Core appointment');
    assert.equal(await page.getByRole('option', { name: 'Tra cứu tài liệu y khoa' }).count(), 0);
    assert.deepEqual(legacy, []);
    assert.deepEqual(failed, []);
    cases.push('No clinical controls, legacy network calls, JavaScript or HTTP 5xx errors');
    await page.screenshot({ path: path.join(runtime, 'browser-staging.png'), fullPage: true });
    fs.writeFileSync(path.join(runtime, 'browser-results.json'), JSON.stringify({ passed: cases.length, cases, synthetic_data_only: true }, null, 2));
    console.log(`Browser staging E2E: ${cases.length} cases passed.`);
  } catch (error) {
    await page.screenshot({ path: path.join(runtime, 'browser-failure.png'), fullPage: true });
    throw error;
  } finally {
    await context.close();
    await browser.close();
  }
})().catch(error => { console.error(error.message); process.exitCode = 1; });
