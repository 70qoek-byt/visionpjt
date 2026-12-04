const tabs = [
  ["upload-tab", "upload-panel"],
  ["camera-tab", "camera-panel"],
  ["samples-tab", "samples-panel"],
];
const imageInput = document.querySelector("#image-input");
const previewWrap = document.querySelector("#preview-wrap");
const previewImage = document.querySelector("#image-preview");
const runButton = document.querySelector("#run-inspection");
const inspectionStatus = document.querySelector("#inspection-status");
const resultPanel = document.querySelector("#result-panel");
const sampleTruth = document.querySelector("#sample-ground-truth");
const cameraVideo = document.querySelector("#camera-video");
const cameraPlaceholder = document.querySelector("#camera-placeholder");
const draftText = document.querySelector("#draft-text");
const practiceButton = document.querySelector("#practice-draft");
const geminiButton = document.querySelector("#gemini-draft");
const downloadButton = document.querySelector("#download-report");
const reviewConfirm = document.querySelector("#review-confirm");
const keyInput = document.querySelector("#gemini-key");
const draftStatus = document.querySelector("#draft-status");
let selectedBlob = null;
let selectedFilename = "inspection.jpg";
let selectedSample = null;
let currentResult = null;
let mediaStream = null;
let previewObjectUrl = null;
let draftSource = null;

function setStatus(element, message, isError = false) {
  element.textContent = message;
  element.classList.toggle("is-error", isError);
}

function setActiveTab(tabId) {
  for (const [buttonId, panelId] of tabs) {
    const active = buttonId === tabId;
    document.querySelector(`#${buttonId}`).classList.toggle("is-active", active);
    document.querySelector(`#${buttonId}`).setAttribute("aria-selected", String(active));
    document.querySelector(`#${panelId}`).classList.toggle("hidden", !active);
  }
  if (tabId !== "camera-tab") stopCamera();
}

for (const [buttonId] of tabs) {
  document.querySelector(`#${buttonId}`).addEventListener("click", () => setActiveTab(buttonId));
}

function showImage(blob, filename, sample = null) {
  selectedBlob = blob;
  selectedFilename = filename;
  selectedSample = sample;
  if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
  previewObjectUrl = URL.createObjectURL(blob);
  previewImage.src = previewObjectUrl;
  previewWrap.classList.remove("hidden");
  resultPanel.classList.add("hidden");
  sampleTruth.classList.add("hidden");
  inspectionStatus.textContent = "";
  currentResult = null;
  draftSource = null;
  document.querySelector("#draft-badge").textContent = "검사 후 작성 가능";
  draftText.value = "";
  reviewConfirm.checked = false;
  reviewConfirm.disabled = true;
  practiceButton.disabled = true;
  geminiButton.disabled = true;
  downloadButton.disabled = true;
}

imageInput.addEventListener("change", () => {
  const file = imageInput.files?.[0];
  if (!file) return;
  showImage(file, file.name);
  imageInput.value = "";
});

for (const eventName of ["dragenter", "dragover"]) {
  document.querySelector(".upload-zone").addEventListener(eventName, (event) => {
    event.preventDefault();
    document.querySelector(".upload-zone").classList.add("is-dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  document.querySelector(".upload-zone").addEventListener(eventName, (event) => {
    event.preventDefault();
    document.querySelector(".upload-zone").classList.remove("is-dragging");
  });
}
document.querySelector(".upload-zone").addEventListener("drop", (event) => {
  const file = event.dataTransfer?.files?.[0];
  if (file) showImage(file, file.name);
});

function stopCamera() {
  if (mediaStream) {
    for (const track of mediaStream.getTracks()) track.stop();
    mediaStream = null;
  }
  cameraVideo.srcObject = null;
  cameraPlaceholder.classList.remove("hidden");
  document.querySelector("#camera-capture").disabled = true;
  document.querySelector("#camera-close").disabled = true;
}

document.querySelector("#camera-open").addEventListener("click", async () => {
  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus(inspectionStatus, "이 브라우저에서 카메라를 사용할 수 없습니다. HTTPS 또는 localhost인지 확인하세요.", true);
    return;
  }
  stopCamera();
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } },
      audio: false,
    });
    cameraVideo.srcObject = mediaStream;
    cameraPlaceholder.classList.add("hidden");
    document.querySelector("#camera-capture").disabled = false;
    document.querySelector("#camera-close").disabled = false;
    setStatus(inspectionStatus, "");
  } catch (error) {
    const message = error?.name === "NotAllowedError"
      ? "카메라 권한이 거부되었습니다. 브라우저 권한 설정을 확인하세요."
      : error?.name === "NotFoundError"
        ? "사용 가능한 카메라 장치를 찾지 못했습니다."
        : "카메라를 열지 못했습니다. 장치 연결과 브라우저 권한을 확인하세요.";
    setStatus(inspectionStatus, message, true);
    stopCamera();
  }
});

document.querySelector("#camera-close").addEventListener("click", () => {
  stopCamera();
  setStatus(inspectionStatus, "카메라 연결을 해제했습니다.");
});

document.querySelector("#camera-capture").addEventListener("click", async () => {
  if (!cameraVideo.videoWidth || !cameraVideo.videoHeight) {
    setStatus(inspectionStatus, "카메라 영상이 준비되지 않았습니다.", true);
    return;
  }
  const canvas = document.createElement("canvas");
  canvas.width = cameraVideo.videoWidth;
  canvas.height = cameraVideo.videoHeight;
  canvas.getContext("2d").drawImage(cameraVideo, 0, 0);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
  stopCamera();
  if (!blob) {
    setStatus(inspectionStatus, "촬영 이미지를 만들지 못했습니다.", true);
    return;
  }
  setActiveTab("upload-tab");
  showImage(blob, "camera-capture.jpg");
  await inspectSelectedImage();
});

window.addEventListener("beforeunload", stopCamera);

async function loadSamples() {
  const list = document.querySelector("#sample-list");
  try {
    const response = await fetch("/api/samples", { cache: "no-store" });
    if (!response.ok) throw new Error("시험 샘플을 불러오지 못했습니다.");
    const data = await response.json();
    list.replaceChildren();
    for (const sample of data.samples) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "sample-button";
      const image = document.createElement("img");
      image.src = sample.image_url;
      image.alt = "";
      image.loading = "lazy";
      const detail = document.createElement("span");
      const title = document.createElement("strong");
      title.textContent = `${sample.expected_label_display} 시험 샘플`;
      const description = document.createElement("small");
      description.textContent = `고정 선정 · ${sample.id}`;
      detail.append(title, description);
      button.append(image, detail);
      button.addEventListener("click", async () => {
        setActiveTab("samples-tab");
        try {
          const sampleResponse = await fetch(sample.image_url, { cache: "no-store" });
          if (!sampleResponse.ok) throw new Error("시험 이미지를 불러오지 못했습니다.");
          const blob = await sampleResponse.blob();
          setActiveTab("upload-tab");
          showImage(blob, `${sample.id}.jpg`, sample);
          await inspectSelectedImage();
        } catch (error) {
          setStatus(inspectionStatus, error.message || "시험 이미지를 불러오지 못했습니다.", true);
        }
      });
      list.append(button);
    }
    if (!data.samples.length) list.textContent = "준비된 시험 샘플이 없습니다.";
  } catch (error) {
    list.textContent = error.message || "시험 샘플을 불러오지 못했습니다.";
  }
}

async function inspectSelectedImage() {
  if (!selectedBlob) {
    setStatus(inspectionStatus, "먼저 검사할 이미지를 선택하세요.", true);
    return;
  }
  runButton.disabled = true;
  setStatus(inspectionStatus, "모델이 이미지를 분석하고 있습니다.");
  resultPanel.classList.add("hidden");
  const body = new FormData();
  body.append("file", selectedBlob, selectedFilename);
  try {
    const response = await fetch("/api/predict", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "검사 요청에 실패했습니다.");
    currentResult = data;
    document.querySelector("#result-label").textContent = data.label === "defect" ? "불량 추정" : "정상 추정";
    document.querySelector("#result-label").className = `result-label ${data.label}`;
    document.querySelector("#result-score").textContent = `${(data.defect_score * 100).toFixed(1)}%`;
    document.querySelector("#result-threshold").textContent = `${(data.threshold * 100).toFixed(1)}%`;
    resultPanel.classList.remove("hidden");
    setStatus(inspectionStatus, "검사를 마쳤습니다.");
    if (selectedSample) {
      sampleTruth.textContent = `시험 샘플 정답: ${selectedSample.expected_label_display}`;
      sampleTruth.classList.remove("hidden");
    }
    practiceButton.disabled = false;
    geminiButton.disabled = false;
    reviewConfirm.disabled = false;
  } catch (error) {
    currentResult = null;
    setStatus(inspectionStatus, error.message || "검사에 실패했습니다.", true);
    practiceButton.disabled = true;
    geminiButton.disabled = true;
  } finally {
    runButton.disabled = false;
  }
}

runButton.addEventListener("click", inspectSelectedImage);
document.querySelector("#clear-image").addEventListener("click", () => {
  selectedBlob = null;
  selectedSample = null;
  imageInput.value = "";
  if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
  previewObjectUrl = null;
  previewImage.removeAttribute("src");
  previewWrap.classList.add("hidden");
  resultPanel.classList.add("hidden");
  sampleTruth.classList.add("hidden");
  currentResult = null;
  draftSource = null;
  practiceButton.disabled = true;
  geminiButton.disabled = true;
  downloadButton.disabled = true;
  draftText.value = "";
  reviewConfirm.checked = false;
  reviewConfirm.disabled = true;
  document.querySelector("#draft-badge").textContent = "검사 후 작성 가능";
  setStatus(inspectionStatus, "이미지를 지웠습니다.");
});

function reportContext() {
  if (!currentResult) return null;
  return {
    result: currentResult.label,
    defect_score: currentResult.defect_score,
    product_name: document.querySelector("#product-name").value.trim(),
    memo: document.querySelector("#inspection-memo").value.trim(),
  };
}

function setDraft(text, source) {
  draftText.value = text;
  draftSource = source;
  document.querySelector("#draft-badge").textContent = source === "gemini" ? "Gemini AI 생성" : "연습용 초안";
  reviewConfirm.checked = false;
  reviewConfirm.disabled = false;
  downloadButton.disabled = true;
  setStatus(draftStatus, source === "gemini" ? "Gemini가 초안을 생성했습니다. 내용을 검토하고 수정하세요." : "연습용 초안을 만들었습니다. AI 생성 결과가 아닙니다.");
}

practiceButton.addEventListener("click", () => {
  const context = reportContext();
  if (!context) return;
  const decision = context.result === "defect" ? "불량 추정" : "정상 추정";
  const product = context.product_name || "미입력";
  const memo = context.memo || "추가 메모 없음";
  setDraft(
    `검사 대상: ${product}\n모델 판정: ${decision}\n불량 모델 점수: ${(context.defect_score * 100).toFixed(1)}% (보정된 실제 불량 확률이 아님)\n\n검사 메모: ${memo}\n\n본 결과는 KolektorSDD 금속 표면 데이터 기반 교육용 모델의 추정입니다. 임의 제품의 품질을 보증하거나 실제 출하 판정을 대체하지 않으며, 최종 판단 전 담당자의 확인이 필요합니다.`,
    "practice",
  );
});

document.querySelector("#clear-key").addEventListener("click", () => {
  keyInput.value = "";
  setStatus(draftStatus, "API 키 입력값을 지웠습니다.");
});

geminiButton.addEventListener("click", async () => {
  const key = keyInput.value.trim();
  const context = reportContext();
  if (!context) return;
  if (!key) {
    setStatus(draftStatus, "Gemini API 키를 입력하거나 연습용 초안을 선택하세요.", true);
    return;
  }
  if (!document.querySelector("#gemini-consent").checked) {
    setStatus(draftStatus, "무료 티어 데이터 처리 안내를 확인하고 동의해 주세요.", true);
    return;
  }
  geminiButton.disabled = true;
  setStatus(draftStatus, "Gemini에 검사 결과·제품명·메모만 전송하고 있습니다. 원본 사진은 전송하지 않습니다.");
  try {
    const response = await fetch("/api/gemini/draft", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Gemini-API-Key": key },
      body: JSON.stringify(context),
      cache: "no-store",
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Gemini 요청에 실패했습니다.");
    setDraft(data.draft, "gemini");
  } catch (error) {
    setStatus(draftStatus, `AI 생성 실패: ${error.message || "요청을 완료하지 못했습니다."} 기존 초안은 변경하지 않았습니다.`, true);
  } finally {
    geminiButton.disabled = false;
  }
});

draftText.addEventListener("input", () => {
  if (reviewConfirm.checked) downloadButton.disabled = !draftText.value.trim();
});
reviewConfirm.addEventListener("change", () => {
  downloadButton.disabled = !reviewConfirm.checked || !draftText.value.trim() || !draftSource;
});

downloadButton.addEventListener("click", async () => {
  const context = reportContext();
  if (!context || !draftSource || !reviewConfirm.checked) return;
  downloadButton.disabled = true;
  setStatus(draftStatus, "검토한 초안을 Word 파일로 준비하고 있습니다.");
  try {
    const response = await fetch("/api/report.docx", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...context,
        draft_text: draftText.value,
        draft_source: draftSource,
        review_confirmed: reviewConfirm.checked,
      }),
      cache: "no-store",
    });
    if (!response.ok) {
      const data = await response.json();
      throw new Error(data.detail || "Word 파일을 만들지 못했습니다.");
    }
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "inspection-report.docx";
    link.click();
    URL.revokeObjectURL(url);
    setStatus(draftStatus, "검토한 Word 보고서를 다운로드했습니다.");
  } catch (error) {
    setStatus(draftStatus, error.message || "Word 파일을 만들지 못했습니다.", true);
  } finally {
    downloadButton.disabled = !reviewConfirm.checked || !draftText.value.trim() || !draftSource;
  }
});

loadSamples();
