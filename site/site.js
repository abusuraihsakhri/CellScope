const theme = document.querySelector('#themeToggle');
function setTheme(mode) {
  document.documentElement.dataset.theme = mode;
  theme.setAttribute('aria-pressed', String(mode === 'dark'));
  theme.setAttribute('aria-label', mode === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
  document.querySelector('#themeLabel').textContent = mode === 'dark' ? 'Dark' : 'Light';
  document.querySelector('meta[name="theme-color"]').content = mode === 'dark' ? '#111210' : '#f8fafc';
}
setTheme(document.documentElement.dataset.theme);
theme.onclick = () => {
  setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
  try { localStorage.setItem('cellscope-theme', document.documentElement.dataset.theme); }
  catch { /* The current page still reflects the selection. */ }
};
document.querySelector('.mobile-menu nav').onclick = () => {
  document.querySelector('.mobile-menu').open = false;
};
const map = document.querySelector('#map');
const views = document.querySelectorAll('.views button');
for (const view of views) {
  view.onclick = () => {
    map.src = view.dataset.image;
    map.alt = view.dataset.alt;
    document.querySelector('.workspace figcaption').textContent = map.alt;
    for (const button of views) button.setAttribute('aria-pressed', String(button === view));
  };
}

async function showPackages() {
  const repo = 'abusuraihsakhri/CellScope';
  const response = await fetch('https://api.github.com/repos/' + repo + '/releases/latest');
  if (!response.ok) return;
  const { assets, tag_name } = await response.json();
  const names = new Set(assets.map(a => a.name));
  for (const [platform, file, label] of [
    ['windows', 'CellScope-windows-arm64.zip', 'Portable ARM64'],
    ['windows', 'CellScope-windows-x64.zip', 'Portable x64'],
    ['windows', 'CellScope-setup-x64.exe', 'Windows installer'],
    ['linux', 'CellScope-linux-amd64.deb', 'Debian / Ubuntu installer']
  ]) {
    if (!names.has(file)) continue;
    const a = document.createElement('a');
    a.textContent = label + ' ↓';
    a.href = 'https://github.com/' + repo + '/releases/download/' + encodeURIComponent(tag_name) + '/' + file;
    document.getElementById(platform).prepend(a);
    document.querySelector('#download .section-head p').textContent = 'Release ' + tag_name + ' · Choose the package for your computer.';
  }
}
showPackages().catch(() => { /* Keep source and release links available offline. */ });
