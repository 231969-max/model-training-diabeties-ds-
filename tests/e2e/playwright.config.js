// PW_CHANNEL=chrome uses the installed Chrome instead of Playwright's own Chromium.
module.exports = { testMatch: '*.spec.js', timeout: 30000, reporter: process.env.CI ? [['list'], ['github']] : 'list', use: { channel: process.env.PW_CHANNEL } };
