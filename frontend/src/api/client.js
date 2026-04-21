import axios from "axios";

const api = axios.create({
  baseURL: "http://localhost:8000",
});

export async function analyzeImage(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await api.post("/analyze/image", form);
  return res.data;
}

export async function analyzeVideo(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await api.post("/analyze/video", form);
  return res.data;
}

export async function analyzeAudio(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await api.post("/analyze/audio", form);
  return res.data;
}
