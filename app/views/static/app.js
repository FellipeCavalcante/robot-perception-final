(() => {
  const zone = document.querySelector("[data-upload-zone]");
  if (zone) {
    const input = zone.querySelector('input[type="file"]');
    const preview = zone.querySelector("[data-upload-preview]");
    const status = zone.querySelector("[data-file-status]");
    const empty = zone.querySelector("[data-upload-empty]");
    const label = zone.querySelector(".file-label");
    let previewUrl;
    const update = () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      const file = input.files[0];
      preview.hidden = true;
      preview.removeAttribute("src");
      empty.hidden = false;
      label.textContent = file ? "Trocar imagem" : "Escolher imagem";
      status.textContent = file
        ? `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB`
        : "";
      if (
        file &&
        ["image/jpeg", "image/png", "image/webp"].includes(file.type)
      ) {
        previewUrl = URL.createObjectURL(file);
        preview.src = previewUrl;
        preview.hidden = false;
        empty.hidden = true;
      }
    };
    preview.addEventListener("error", () => {
      preview.hidden = true;
      empty.hidden = false;
      status.textContent =
        "Não foi possível exibir a prévia. Selecione uma imagem válida.";
    });
    input.addEventListener("change", update);
    ["dragenter", "dragover"].forEach((event) =>
      zone.addEventListener(event, (e) => {
        e.preventDefault();
        zone.classList.add("is-dragging");
      }),
    );
    ["dragleave", "drop"].forEach((event) =>
      zone.addEventListener(event, (e) => {
        e.preventDefault();
        zone.classList.remove("is-dragging");
      }),
    );
    zone.addEventListener("drop", (e) => {
      if (!e.dataTransfer.files.length) return;
      const transfer = new DataTransfer();
      transfer.items.add(e.dataTransfer.files[0]);
      input.files = transfer.files;
      update();
    });
  }
  document.querySelectorAll("form[data-busy-label]").forEach((form) => {
    form.addEventListener("submit", () => {
      form.setAttribute("aria-busy", "true");
      const button = form.querySelector('button[type="submit"]');
      button.disabled = true;
      button.textContent = form.dataset.busyLabel;
    });
  });
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) window.location.reload();
  });
})();
