(function () {
  const gallery = document.getElementById("case-gallery");
  const status = document.getElementById("gallery-status");
  if (!gallery || !status) return;

  function formatVolume(cm3) {
    const n = Number(cm3);
    if (!Number.isFinite(n) || n === 0) return "No tumor detected";
    return (Math.round(n * 10) / 10) + " cm³";
  }

  function card(caseRow) {
    const id = caseRow.case_id;
    const kindLabel = caseRow.kind === "real"
      ? "Patient scan (de-identified)"
      : caseRow.kind === "upload"
        ? "Uploaded scan"
        : "BraTS dataset";
    const viewer = "/viewer?case=" + encodeURIComponent(id);
    const tour = viewer + "&tour=1";
    const article = document.createElement("article");
    article.className = "case-card";

    const media = document.createElement("a");
    media.className = "case-preview";
    media.href = viewer;
    if (caseRow.preview) {
      const img = document.createElement("img");
      img.src = caseRow.preview;
      img.alt = "Preview of " + id;
      media.appendChild(img);
    } else {
      const placeholder = document.createElement("span");
      placeholder.className = "preview-placeholder";
      placeholder.textContent = "No preview";
      media.appendChild(placeholder);
    }

    const body = document.createElement("div");
    body.className = "case-body";

    const title = document.createElement("h3");
    const titleLink = document.createElement("a");
    titleLink.href = viewer;
    titleLink.textContent = id;
    title.appendChild(titleLink);

    const tag = document.createElement("span");
    tag.className = "case-tag";
    tag.textContent = kindLabel;

    const meta = document.createElement("p");
    meta.className = "case-meta";
    const volumeText = formatVolume(caseRow.tumor_volume_cm3);
    meta.textContent =
      (volumeText === "No tumor detected" ? volumeText : "Tumor " + volumeText) +
      " · " + String(caseRow.structure_count) + " structures";

    body.appendChild(title);
    body.appendChild(tag);
    body.appendChild(meta);

    if (caseRow.thick_slices) {
      const note = document.createElement("p");
      note.className = "case-note";
      note.textContent = "Thick slices: tumor boundary is approximate";
      body.appendChild(note);
    }

    const actions = document.createElement("p");
    actions.className = "case-actions";
    const open = document.createElement("a");
    open.href = viewer;
    open.textContent = "Open";
    const guided = document.createElement("a");
    guided.href = tour;
    guided.textContent = "Guided tour";
    actions.appendChild(open);
    actions.appendChild(guided);
    body.appendChild(actions);

    article.appendChild(media);
    article.appendChild(body);
    return article;
  }

  fetch("/api/cases")
    .then(function (response) {
      if (!response.ok) throw new Error("Could not load cases");
      return response.json();
    })
    .then(function (rows) {
      gallery.replaceChildren();
      if (!rows.length) {
        status.textContent = "No built cases yet. Open a scan to build one.";
        return;
      }
      status.textContent = "";
      rows.forEach(function (row) {
        gallery.appendChild(card(row));
      });
    })
    .catch(function () {
      status.textContent = "Could not load the case list.";
    });
})();
