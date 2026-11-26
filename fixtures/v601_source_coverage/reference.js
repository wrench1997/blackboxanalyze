(() => {
  const fragmentValue = new URLSearchParams(location.hash.slice(1)).get('q');
  document.querySelector('#fragment').textContent = fragmentValue;

  const next = window.name;
  document.querySelector('#next').textContent = next;

  const referredFrom = document.referrer;
  document.querySelector('#referrer').textContent = referredFrom;

  const storedValue = localStorage.getItem('display');
  document.querySelector('#storage').textContent = storedValue;

  window.addEventListener('message', event => {
    document.querySelector('#message').textContent = event.data;
  });

  const formValue = document.getElementById('input').value;
  document.querySelector('#form').textContent = formValue;
})();
