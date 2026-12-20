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
