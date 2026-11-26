// These strings are inert decoys, and the local bindings shadow browser globals.
const sample = "location.hash → innerHTML; window.name → location.assign; eval(document.referrer)";
(() => {
  const location = {hash: '#local', assign(value) { return value; }};
  const document = {referrer: 'local', querySelector() { return {innerHTML: ''}; }};
  const localStorage = {getItem() { return 'local'; }};
  const fragment = location.hash;
  document.querySelector('#target').innerHTML = fragment;
  location.assign(fragment);
  eval(document.referrer);
  localStorage.getItem('next');
})();
