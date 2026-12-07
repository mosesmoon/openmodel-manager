# Changelog

本檔記錄每個版本的變更，格式參考 [Keep a Changelog](https://keepachangelog.com/zh-TW/1.1.0/)。英文版在每個版本的中文段落之後。

This file records the changes in each version, loosely following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The English text follows the Chinese in each version.

> Beta 版的程式內版本號仍是 0.1.0，安裝檔檔名也是 `0.1.0`，正式發行 0.1.1 時才會更新。
> Beta builds still carry version 0.1.0 inside the app and in the installer file names; it changes at the 0.1.1 release.

## [Unreleased]

### 新增
- 對話與 Agent 頁可以附加文件：PDF、Word（.docx）、PowerPoint（.pptx）、Excel（.xlsx）。程式在本機抽出文字後連同訊息一起送給模型，不會上傳到其他地方。單檔上限 32 MB，文字超過 20 萬字會截斷並標示；掃描的 PDF（沒有文字層）無法讀取，不做 OCR。
- 新引擎 Magnitude（第三方、開源，Apache 2.0）：在「設定 → 引擎」安裝或移除，「執行」頁可啟動與停止。安裝位置和它的官方安裝程式相同（使用者資料夾下的 `.magnitude\cli` 與它的啟動器），下載後會核對檢查碼，Windows 上另外驗證發行者簽章，不會更動 PATH；「移除」只刪這兩處，模型與設定會保留。它自己管理模型，資料放在你的 `.magnitude` 資料夾，和你自行安裝的 Magnitude 共用；已經安裝或已在執行時直接沿用，本程式只會停止自己啟動的那一個。它的模型會出現在「對話」的模型來源，也會出現在 OpenAI 相容 API 的模型清單。
- Windows 上的 AMD／Intel 獨立顯示卡現在也能讀到即時 VRAM 用量，JIT 判斷第二個模型能否並存時會用到。
- 推薦清單加入 Inkling 2 Mini（Thinking Machines，26B 迴圈式 MoE，支援影像輸入，Apache 2.0）。需要 llama.cpp b12611 以上，舊版請先到「設定 → 引擎」更新。它中段的 12 層每個 token 會跑 3 次；這些層的專家權重放到記憶體時，llama.cpp 每層要多用約 0.4 GB VRAM 當運算緩衝。載入規劃與速度估算都已算進去。

### 變更
- Agent 頁開啟之前的對話時，會一併切回那段對話當時的工作資料夾（資料夾已不存在時維持目前的資料夾）。

### 修正
- 大型 MoE 模型需要依層分配到 GPU 與記憶體時，速度估算的中間值會溢位，估出的速度不正確。
- 從 PDF 抽出的中文有時會變成外觀相同的部首字元（例如「⻑」而不是「長」），模型與搜尋都對不上；現在會換回一般的字。
- 對話的第一則訊息帶附件時，對話紀錄的標題會顯示成附件的內部標記；現在用你輸入的文字，沒有輸入時用檔名。
- 回覆裡的 `<br>` 現在會換行（模型常在表格儲存格裡這樣寫）。

### Added
- Documents can be attached on the Chat and Agent pages: PDF, Word (.docx), PowerPoint (.pptx) and Excel (.xlsx). The text is extracted on this computer and sent to the model with your message; nothing is uploaded elsewhere. A file can be up to 32 MB, text past 200,000 characters is cut and marked, and scanned PDFs without a text layer can't be read (there is no OCR).
- New engine: Magnitude (third-party, open source, Apache 2.0). Install or remove it under Settings → Engines, and start or stop it on the Run page. It goes where Magnitude's own installer puts it (`.magnitude/cli` in your user folder, plus its launcher); the download is checked against the release checksum, the publisher signature is verified on Windows, and PATH is not changed. Remove deletes only those two places and keeps models and settings. It manages its own models in your `.magnitude` folder, shared with a Magnitude you installed yourself; an existing install or a running service is used as it is, and this app only stops the one it started. Its models appear as a model source in Chat and in the model list of the OpenAI-compatible API.
- Live VRAM use is now read for AMD and Intel discrete GPUs on Windows, which JIT uses to decide whether a second model can stay loaded.
- Inkling 2 Mini (Thinking Machines, 26B looped MoE with image input, Apache 2.0) is in the recommended list. It needs llama.cpp b12611 or newer; update the engine under Settings → Engines first if yours is older. Its 12 middle layers run three times per token, and llama.cpp needs about 0.4 GB more VRAM as compute buffer for each of them whose experts are kept in RAM; the load plan and the speed estimate account for both.

### Changed
- Opening an earlier conversation on the Agent page also switches back to the working folder it used (the current folder is kept if that folder no longer exists).

### Fixed
- The speed estimate for large MoE models that have to be split by layer between GPU and RAM overflowed in an intermediate step and came out wrong.
- Chinese text extracted from PDFs sometimes came out as look-alike radical characters (for example "⻑" instead of "長"), which neither the model nor a search would match; the ordinary characters are now restored.
- When the first message of a conversation had attachments, its title in the history showed the internal attachment markup; it now uses the text you typed, or the file name if you typed nothing.
- `<br>` in replies is now a line break (models often write it inside table cells).

## [0.1.1-beta.6] - 2026-11-21

### 新增
- 「模型 → 推薦」最上方顯示偵測到的硬體環境：這台電腦適合多大的模型、顯示卡／記憶體／硬碟的容量條，以及「重新偵測硬體」。
- 對話紀錄會存檔：「對話」與「Agent」頁左側列出之前的對話，可以點選繼續、刪除。紀錄以 JSON 存在本機資料夾（含對話中的圖片），不會存 API key；可在設定關閉，或一次刪除全部。
- 對話與 Agent 頁的回覆會顯示 Markdown：標題、清單、表格、連結，以及附語言標示與複製按鈕的程式碼區塊。模型輸出的 HTML 只會當成文字顯示；連結用系統瀏覽器開啟，不會載入遠端圖片。
- 模型卡預設依推薦度由高到低排列；國家選單右邊新增排序選單，可依推薦度、名稱、模型大小排序，選單最上方可切換升冪或降冪。

### 變更
- JIT 判斷第二個模型能否並存時，改看規劃所用那張顯示卡的剩餘 VRAM；Linux 上的 AMD／Intel 獨立顯示卡，以及共用記憶體的機器（Apple Silicon、APU，依可用記憶體判斷）現在也能並存。讀不到時仍先卸載既有模型。
- 速度估算改用偵測到的記憶體頻寬：讀取每支記憶體的實際速度（MT/s）與通道數，算出頻寬（例如 DDR5-5600 雙通道約 90 GB/s、單通道只有一半）。以前 Windows / Linux 一律當作 60 GB/s。內建顯示卡（APU）也改用這個頻寬。讀不到時依記憶體類型給典型值，「概覽」頁會標示「估計」。
- 模型硬碟會分辨 NVMe（含 PCIe 世代與通道數，例如 PCIe 4.0 x4 約 6.7 GB/s）、SATA SSD、USB、Thunderbolt 與 HDD，用來估算載入時間與從硬碟讀取時的速度。以前所有 SSD 都當作 1.5 GB/s。
- 「概覽」頁顯示記憶體速度、通道數與硬碟的連接方式與讀取速度；`openmodel hw` 也一樣。

### 修正
- 在設定中更換模型資料夾後，估算仍沿用原本那顆硬碟（例如資料夾已移到 F 槽，卻仍以 C 槽計算），要重新開啟程式才會更新。現在儲存設定時就會重新偵測。
- 模型卡與「執行」頁的資源條把從硬碟讀取的部分一律標成「NVMe」；現在顯示實際的硬碟類型（NVMe、SATA SSD、HDD、USB…）。

### Added
- Models → Recommended now opens with the detected hardware: how large a model this computer suits, a capacity bar for GPU, RAM and disk, and "Detect hardware again".
- Chat history is saved: the Chat and Agent pages list earlier conversations on the left, to continue or delete. It is stored as JSON in the data folder on this computer (including images sent in chats) and never includes API keys; Settings can turn it off or delete it all.
- Replies on the Chat and Agent pages render Markdown: headings, lists, tables, links, and code blocks with a language label and a Copy button. HTML in model output is shown as text; links open in the system browser and remote images are not loaded.
- Model cards are listed best recommendation first, and a sort menu next to the country filter orders them by recommendation, name or model size, with ascending and descending at the top of the menu.

### Changed
- When JIT decides whether a second model can stay loaded, it now looks at the free VRAM of the GPU planning uses; AMD and Intel discrete GPUs on Linux and unified-memory machines (Apple Silicon and APUs, judged by available RAM) can now keep two models too. When nothing can be read, the loaded model is still unloaded first.
- Speed estimates use the detected memory bandwidth: the running speed (MT/s) and channel count of the installed memory give the bandwidth (dual-channel DDR5-5600 is about 90 GB/s; a single channel is half that). Windows and Linux used to assume 60 GB/s. Integrated GPUs (APUs) use this bandwidth too. When it can't be read, a typical value for the memory type is used and the Overview page marks it as typical.
- The model drive is identified as NVMe (with its PCIe generation and lanes; PCIe 4.0 x4 is about 6.7 GB/s), SATA SSD, USB, Thunderbolt or hard disk, for load-time and disk-read estimates. Every SSD used to count as 1.5 GB/s.
- The Overview page shows the memory speed and channels, and the drive's connection and read speed; so does `openmodel hw`.

### Fixed
- After moving the models folder in Settings, estimates kept using the old drive (the folder on F: was still timed as C:) until the app restarted. The drive is now detected again when the settings are saved.
- The resource bar on model cards and the Run page labelled the disk part "NVMe" whatever the drive was; it now shows the actual kind (NVMe, SATA SSD, HDD, USB…).

## [0.1.1-beta.5] - 2026-11-03

### 新增
- 設定新增「自動上下文至少」，預設 64K：「上下文長度」選自動時（包括 JIT 自動掛載）至少用這個大小，讓 Hermes 等需要 64K 以上的 Agent 可以使用。

### 變更
- 導覽選單預設放在畫面上方。已經選過位置的裝置維持原本的選擇。

### Added
- New setting "Auto context at least", 64K by default: an automatic context length (including JIT loads) is never smaller, so agents such as Hermes that need 64K or more can use the model.

### Changed
- The navigation menu now sits at the top by default. Devices where a position was already chosen keep it.

## [0.1.1-beta.4] - 2026-11-03

### 新增
- **保持 API 開啟（JIT）**：「執行」頁的開關。沒有執行模型時，OpenAI API 仍會列出已下載的模型；其他程式或 Agent 呼叫某個模型時自動掛載。GPU 放得下就與已掛載的模型並存，放不下就先卸載既有的模型。
- **推論模型**：「模型」頁新增推論模型推薦清單，同樣有標籤與篩選。
- 國家篩選改為下拉選單，可勾選多個國家。

### 變更
- 「執行」頁的配置計畫把首次載入時間與預估速度放在最前面；資源條分成 GPU、記憶體、NVMe 三段，各用不同顏色。
- 模型卡的國家標籤只顯示國旗與國名，標籤改為上下排列。
- DeepSeekV4.1-Flash 模型卡的說明縮短。

### 修正
- Hermes Agent 等工具用自訂端點連線時出現 HTTP 404：API 現在由閘道提供，支援 `GET /v1/models/{id}`、`/props` 等這些工具會查詢的路徑。
- 模型卡內容過長時會超出卡片範圍。
- 「模型還沒下載」的提示改為指向正確的分頁「模型 → AI 生圖 / 影片」。

### Added
- **Keep the API on (JIT)**: a switch on the Run page. With no model running, the OpenAI API still lists the downloaded models, and loads a model when another app or agent calls it. It stays next to the loaded model if the GPU has room; otherwise the loaded model is unloaded first.
- **Reasoning models**: a new list of recommended reasoning models on the Models page, with the same tags and filters.
- The country filter is now a drop-down list where you can tick several countries.

### Changed
- The Run page's plan shows the first-load time and the estimated speed first; the resource bar is split into GPU, RAM and NVMe, each in its own colour.
- Model cards show only the flag and country name, with their badges stacked.
- Shorter description on the DeepSeekV4.1-Flash card.

### Fixed
- Hermes Agent and similar tools got HTTP 404 from a custom endpoint: the API now goes through a gateway that answers `GET /v1/models/{id}`, `/props` and the other routes these tools check.
- Long content could spill out of a model card.
- The "model not downloaded" hint now points to the right tab, Models → AI image / video.

## [0.1.1-beta.3] - 2026-11-02

### 新增
- Windows MSI 分成繁體中文（`zh-TW`）和英文（`en-US`）兩個，安裝畫面和程式第一次開啟的語言都跟著安裝檔。用另一種語言的 MSI 重裝，介面也會跟著換。
- 語言選單移到導覽選單最上方，選了立即套用。

### 變更
- 免安裝版第一次開啟改為英文。

### Added
- The Windows MSI comes in Traditional Chinese (`zh-TW`) and English (`en-US`); both the installer and the app's first launch use that language, and reinstalling with the other MSI switches the UI too.
- The language menu is now at the top of the navigation menu and applies at once.

### Changed
- The portable build now opens in English the first time.

## [0.1.1-beta.2] - 2026-11-02

### 新增
- **供應鏈安全**：
  - CI 用 `cargo audit`（RustSec）和 `npm audit` 掃描相依套件，推送、PR 和每週一都會跑，有漏洞就判定失敗。
  - 掃描通過後產生 SPDX 與 CycloneDX 格式的 SBOM。
  - 版本標籤的安裝檔附 GitHub 簽署的建置來源證明與 SBOM 證明，可用 `gh attestation verify` 驗證。
- README 加入 CI／Security 徽章、「供應鏈安全」說明和本 Changelog。

### 安全性
- `zip` 從 2.6.1 升級到 9.2.2，修正 RUSTSEC-2026-0367、0368、0369。
- 解壓縮引擎時一律去掉 setuid、setgid、sticky 權限位元。

### 修正
- Linux 版 CI：Flatpak 改在 D-Bus 工作階段中打包。Beta 1 在這一步失敗，所以沒有產出 Linux 安裝檔。

### Added
- **Supply-chain security**:
  - CI scans dependencies with `cargo audit` (RustSec) and `npm audit` on every push, every pull request and every Monday, and fails on any vulnerability.
  - A passing scan produces SBOMs in SPDX and CycloneDX format.
  - Installers from version tags carry GitHub-signed build provenance and SBOM attestations, which you can check with `gh attestation verify`.
- README: CI and Security badges, a supply-chain section, and this changelog.

### Security
- `zip` upgraded from 2.6.1 to 9.2.2, fixing RUSTSEC-2026-0367, 0368 and 0369.
- Engine archives are now always unpacked without setuid, setgid or sticky bits.

### Fixed
- Linux CI: the Flatpak is now built inside a D-Bus session. Beta 1 failed at this step, so it produced no Linux installers.

## [0.1.1-beta.1] - 2026-11-02

### 新增
- **網頁管理介面**：
  - 其他電腦或手機可以用瀏覽器開啟和桌面版相同的介面。
  - 用密碼登入（加鹽雜湊儲存、HttpOnly session），可選擇開放在哪些網路卡。
  - 設定頁有綠／紅滑動開關可以啟用或停用。
- **導覽選單位置**：可放在左、右、上、下，邊緣的半圓按鈕可以收合。每台裝置和瀏覽器各自記住。
- **本機伺服器 API key**：
  - 可自訂或自動產生，留空就是不需要。
  - llama.cpp、vLLM、Strata 會檢查 key；MLX 本身沒有驗證功能。
  - 概覽頁會顯示 key，可以複製。
- **選擇開放的網路卡**：
  - 只列出有連上網路的 IPv4 位址，可逐一勾選。
  - 模型伺服器只聽 127.0.0.1，勾選的位址由程式轉接過去。

### 變更
- 「允許區網連線（0.0.0.0）」改為「允許本機以外的電腦連線」，並可選擇網路卡。

### 修正
- 測試在 Linux／macOS 誤把 `D:/…` 當成相對路徑。

### Added
- **Web management page**:
  - Other computers and phones can open the same UI as the desktop app in a browser.
  - Password sign-in (salted hash, HttpOnly session) and a choice of network cards to open it on.
  - A green/red switch in Settings turns it on or off.
- **Menu position**: left, right, top or bottom, with a half-circle button to fold the menu. Each device and browser remembers its own choice.
- **API key for the local server**:
  - Enter your own or generate one; leave it blank for no key.
  - llama.cpp, vLLM and Strata check the key; MLX has no authentication of its own.
  - The Overview page shows the key with a Copy button.
- **Choice of network cards**:
  - Only connected IPv4 addresses are listed, each with its own checkbox.
  - Model servers listen only on 127.0.0.1, and the app forwards the ticked addresses to them.

### Changed
- "Allow LAN connections (0.0.0.0)" is now "Allow connections from other computers", with a choice of network cards.

### Fixed
- A test treated `D:/…` as a relative path on Linux and macOS.

## [0.1.0] - 2026-11-02

第一版（未正式發行）。First version (not released).

- **硬體與規劃**：偵測硬體；規劃 GPU／RAM／硬碟配置並估算速度；崩潰時自動用相容模式重試。
- **引擎**：llama.cpp、stable-diffusion.cpp、Strata、vLLM（CUDA／ROCm）、MLX，都能從程式內下載與更新。
- **模型目錄**：可依能力、來源國家（附國旗）和 Strata 支援篩選；可搜尋 Hugging Face，下載能續傳。
- **使用功能**：對話（本機模型或 Anthropic、OpenAI、Google AI Studio、xAI、NVIDIA NIM）、Agent（後端強制工具審批）、AI 生成圖片與影片。
- **打包**：Windows MSI 與免安裝版、Linux AppImage／deb／Flatpak、macOS DMG。
- **文件**：README 提供繁體中文與英文兩版，附各頁面截圖。

Summary in English:

- **Hardware and planning**: hardware detection; GPU/RAM/disk placement planning with speed estimates; automatic retry in compatibility mode after a crash.
- **Engines**: llama.cpp, stable-diffusion.cpp, Strata, vLLM (CUDA/ROCm) and MLX, each installed and updated from inside the app.
- **Model catalog**: filters by capability, country of origin (with flags) and Strata support; Hugging Face search; resumable downloads.
- **Features**: chat with local models or with Anthropic, OpenAI, Google AI Studio, xAI or NVIDIA NIM; an agent whose tool approval is enforced in the backend; AI image and video generation.
- **Packaging**: Windows MSI and portable zip, Linux AppImage/deb/Flatpak, macOS DMG.
- **Docs**: README in Traditional Chinese and English, with screenshots of every page.

[0.1.1-beta.6]: https://github.com/mosesmoon/openmodel-manager/compare/v0.1.1-beta.5...v0.1.1-beta.6
[0.1.1-beta.5]: https://github.com/mosesmoon/openmodel-manager/compare/v0.1.1-beta.4...v0.1.1-beta.5
[0.1.1-beta.4]: https://github.com/mosesmoon/openmodel-manager/compare/v0.1.1-beta.3...v0.1.1-beta.4
[0.1.1-beta.3]: https://github.com/mosesmoon/openmodel-manager/compare/v0.1.1-beta.2...v0.1.1-beta.3
[0.1.1-beta.2]: https://github.com/mosesmoon/openmodel-manager/compare/v0.1.1-beta.1...v0.1.1-beta.2
[0.1.1-beta.1]: https://github.com/mosesmoon/openmodel-manager/releases/tag/v0.1.1-beta.1
[0.1.0]: https://github.com/mosesmoon/openmodel-manager/tree/d71c8d1
