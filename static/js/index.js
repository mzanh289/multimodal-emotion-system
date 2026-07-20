function handleFileChange(input) {
  const fileLabel = document.getElementById('fileLabel');
  if (input.files && input.files[0]) {
    fileLabel.textContent = 'Selected: ' + input.files[0].name;
    fileLabel.classList.add('text-primary');
  }
}
