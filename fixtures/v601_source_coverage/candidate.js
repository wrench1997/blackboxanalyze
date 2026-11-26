(() => {
  const queryValue = new URLSearchParams(location.search).get('q');
  document.querySelector('#query').innerHTML = queryValue;

  const fragmentValue = new URLSearchParams(location.hash.slice(1)).get('q');
  document.querySelector('#fragment').innerHTML = fragmentValue;

  const next = window.name;
  location.assign(next);

  const referredFrom = document.referrer;
  eval(referredFrom);

  const storedDestination = localStorage.getItem('next');
  document.querySelector('#link').setAttribute('href', storedDestination);

  window.addEventListener('message', event => {
    document.write(event.data);
  });

  const formValue = document.getElementById('input').value;
  document.querySelector('#output').insertAdjacentHTML('beforeend', formValue);
})();
