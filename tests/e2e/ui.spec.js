// Browser checks against the running containers. UI_URL defaults to http://localhost:4200.
const { test, expect } = require('@playwright/test');
const ui = process.env.UI_URL || 'http://localhost:4200';

test('the dashboard shows a prediction that came from the PHP API', async ({ page }) => {
  await page.goto(ui);
  await expect(page.locator('#prediction-result-display')).toContainText('Live PHP API');
  await expect(page.locator('.backend-badge')).toContainText('PHP API connected');
});

test('the triage page recommends the missing test', async ({ page }) => {
  await page.goto(ui);
  await page.locator('#triage-link').click();
  await page.getByRole('button', { name: 'Assess record' }).click();
  await expect(page.locator('#out')).toContainText('Order next: HbA1c');
  await page.locator('input[name=hba1c]').fill('8.9');
  await page.getByRole('button', { name: 'Assess record' }).click();
  await expect(page.locator('#out')).toContainText('Decision: diabetes likely');
});
