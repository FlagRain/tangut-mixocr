/* 西夏文 OCR —— 界面语言：简体中文、繁體中文、English、日本語、Français
 * 译文全在这个文件里。页面上的固定文字用 data-i18n（纯文字）、data-i18n-html（带 <b> 之类）、
 * data-i18n-title / -placeholder / -aria-label 标出键名；脚本里拼出来的文字用 t("键", {参数})。
 * 本文件在 <head> 里同步加载：页面显示之前就定好语言，非中文界面不会先闪一下中文。
 * 查字表的释义来自数据本身（汉义、英义），不在这里翻译。
 */
"use strict";

(() => {
  const LANGS = [["zh-CN", "简体中文"], ["zh-TW", "繁體中文"], ["en", "English"], ["ja", "日本語"], ["fr", "Français"]];
  const CODES = LANGS.map(([c]) => c);

  /* 每个键依次是：简体中文、繁體中文、English、日本語、Français（和 LANGS 的顺序一致）。
   * 跟数量有关的英文、法文写成 {one, other}，按参数 n 选；{name} 换成参数，{@键} 换成另一条译文。
   * 法文里 ? ! ; : » 前和 « 后的空格会自动换成不断行空格。 */
  const D = {
    /* ---- 页面、顶栏 */
    "meta.title": ["西夏文 OCR", "西夏文 OCR", "Tangut OCR", "西夏文字 OCR", "OCR tangoute"],
    "brand.name": ["西夏文", "西夏文", "Tangut", "西夏文字", "Tangoute"],      // 左上角字标的名称部分，后面固定跟 OCR
    "lang.title": ["界面语言", "介面語言", "Language", "表示言語", "Langue"],

    /* ---- 关于、更新记录 */
    "about.btn": ["关于", "關於", "About", "概要", "À propos"],
    "about.title": ["关于", "關於", "About", "概要", "À propos"],
    "about.p1": [
      "这是一个西夏文 OCR 工具。支持上传扫描页、照片或 PDF 识别西夏字、汉字、标点及拟音，支持横排与竖排文本。",
      "這是一個西夏文 OCR 工具。支援上傳掃描頁、照片或 PDF 辨識西夏字、漢字、標點及擬音，支援橫排與直排文本。",
      "A Tangut OCR tool. Upload a scan, a photo or a PDF to recognize Tangut, Chinese, punctuation and phonetic reconstructions, in horizontal or vertical text.",
      "西夏文字の OCR ツールです。スキャン画像・写真・PDF をアップロードして、西夏文字・漢字・句読点・推定音を認識できます。横書きと縦書きに対応しています。",
      "Un outil d’OCR pour le tangoute. Importez une page numérisée, une photo ou un PDF pour reconnaître le tangoute, le chinois, la ponctuation et les reconstructions phonétiques, en texte horizontal ou vertical."],
    "about.p2": [
      "识别结果中，若发现错字可直接修改。提交的纠错经人工审核后，会用于训练下一版模型。",
      "辨識結果中，若發現錯字可直接修改。送出的糾錯經人工審核後，會用於訓練下一版模型。",
      "If you spot a wrong character in the result, you can edit it directly. Submitted corrections are reviewed by hand and then used to train the next version of the model.",
      "認識結果に誤りがあれば、そのまま修正できます。送信された修正は人による確認を経て、次のバージョンのモデルの学習に使われます。",
      "Si vous repérez un caractère erroné dans le résultat, vous pouvez le corriger directement. Les corrections envoyées sont vérifiées à la main, puis servent à entraîner la version suivante du modèle."],
    "about.p3": [
      "代码和模型：<a href='https://github.com/FlagRain/tangut-mixocr' target='_blank' rel='noopener'>FlagRain/tangut-mixocr</a>。行检测用 PaddleOCR PP-OCRv6（Apache-2.0），西夏字体用 Noto Serif Tangut（SIL OFL 1.1）。",
      "程式碼和模型：<a href='https://github.com/FlagRain/tangut-mixocr' target='_blank' rel='noopener'>FlagRain/tangut-mixocr</a>。行偵測用 PaddleOCR PP-OCRv6（Apache-2.0），西夏字型用 Noto Serif Tangut（SIL OFL 1.1）。",
      "Code and model: <a href='https://github.com/FlagRain/tangut-mixocr' target='_blank' rel='noopener'>FlagRain/tangut-mixocr</a>. Line detection: PaddleOCR PP-OCRv6 (Apache-2.0). Tangut font: Noto Serif Tangut (SIL OFL 1.1).",
      "コードとモデル：<a href='https://github.com/FlagRain/tangut-mixocr' target='_blank' rel='noopener'>FlagRain/tangut-mixocr</a>。行検出：PaddleOCR PP-OCRv6（Apache-2.0）。西夏文字フォント：Noto Serif Tangut（SIL OFL 1.1）。",
      "Code et modèle : <a href='https://github.com/FlagRain/tangut-mixocr' target='_blank' rel='noopener'>FlagRain/tangut-mixocr</a>. Détection des lignes : PaddleOCR PP-OCRv6 (Apache-2.0). Police tangoute : Noto Serif Tangut (SIL OFL 1.1)."],
    "about.log": ["更新记录", "更新紀錄", "Changes", "更新履歴", "Historique"],
    "about.close": ["关闭", "關閉", "Close", "閉じる", "Fermer"],
    "log.v3": [
      "<li>支持竖排，按列从右向左识别。</li>" +
      "<li>《同音》刻本字头识别率从 53% 提升至 73%。</li>" +
      "<li>线上模型版本由 v1 直接升级至 v3，包含 v2 的全部改进。</li>",
      "<li>支援直排，按列從右向左辨識。</li>" +
      "<li>《同音》刻本字頭辨識率從 53% 提升至 73%。</li>" +
      "<li>線上模型版本由 v1 直接升級至 v3，包含 v2 的全部改進。</li>",
      "<li>Vertical text supported, read column by column from right to left.</li>" +
      "<li>Recognition of headwords in the woodblock <i>Tongyin</i> rose from 53% to 73%.</li>" +
      "<li>The live model goes straight from v1 to v3, including all v2 improvements.</li>",
      "<li>縦書きに対応。列ごとに右から左へ認識します。</li>" +
      "<li>『同音』木版本の見出し字の認識率が 53% から 73% に向上。</li>" +
      "<li>公開中のモデルを v1 から v3 に直接更新。v2 の改良もすべて含みます。</li>",
      "<li>Prise en charge du texte vertical, lu colonne par colonne de droite à gauche.</li>" +
      "<li>Reconnaissance des entrées du <i>Tongyin</i> xylographié : de 53 % à 73 %.</li>" +
      "<li>Le modèle en ligne passe directement de la v1 à la v3, avec toutes les améliorations de la v2.</li>"],
    "log.v2": [
      "<li>扩充西夏文语料与文海字体，训练时加入手写模拟。</li>" +
      "<li>《碎金》论文中的手写西夏字识别率从 64% 提升至 79%。</li>",
      "<li>擴充西夏文語料與文海字型，訓練時加入手寫模擬。</li>" +
      "<li>《碎金》論文中的手寫西夏字辨識率從 64% 提升至 79%。</li>",
      "<li>More Tangut text and the Wenhai font added to training, with simulated handwriting.</li>" +
      "<li>Recognition of handwritten Tangut in the <i>Suijin</i> study rose from 64% to 79%.</li>",
      "<li>西夏文のテキストと文海フォントを拡充し、手書きを模した学習を追加。</li>" +
      "<li>『碎金』の論文にある手書き西夏文字の認識率が 64% から 79% に向上。</li>",
      "<li>Plus de textes tangoutes et la police Wenhai à l’entraînement, avec une écriture manuscrite simulée.</li>" +
      "<li>Reconnaissance du tangoute manuscrit de l’étude du <i>Suijin</i> : de 64 % à 79 %.</li>"],
    "log.v1": [
      "<li>网站上线，支持横排夏汉混排识别。</li>" +
      "<li>扫描书页的西夏字识别准确率约 99%。</li>",
      "<li>網站上線，支援橫排夏漢混排辨識。</li>" +
      "<li>掃描書頁的西夏字辨識準確率約 99%。</li>",
      "<li>Site launched, recognizing horizontal mixed Tangut and Chinese text.</li>" +
      "<li>About 99% of Tangut characters recognized correctly on scanned book pages.</li>",
      "<li>サイト公開。横書きの西夏文字・漢字混在テキストの認識に対応。</li>" +
      "<li>スキャンした書籍ページでの西夏文字の認識精度は約 99%。</li>",
      "<li>Mise en ligne, avec la reconnaissance des lignes horizontales mêlant tangoute et chinois.</li>" +
      "<li>Environ 99 % des caractères tangoutes reconnus correctement sur des pages de livres numérisées.</li>"],

    /* ---- 首页 */
    "drop.title": ["上传图片或 PDF", "上傳圖片或 PDF", "Upload an image or PDF", "画像または PDF をアップロード", "Importer une image ou un PDF"],
    "drop.uploading": ["正在上传 {name}…", "正在上傳 {name}…", "Uploading {name}…", "{name} をアップロード中…", "Envoi en cours : {name}…"],
    "drop.image": ["图片", "圖片", "image", "画像", "image"],
    "home.sample": ["示例", "範例", "Sample", "サンプル", "Exemple"],

    /* ---- 识别页工具栏、看图 */
    "work.new": ["换文件", "換檔案", "Another file", "別のファイル", "Autre fichier"],
    "page.prev": ["上一页", "上一頁", "Previous page", "前のページ", "Page précédente"],
    "page.next": ["下一页", "下一頁", "Next page", "次のページ", "Page suivante"],
    "copy.all": ["复制", "複製", "Copy", "コピー", "Copier"],
    "download.txt": ["TXT", "TXT", "TXT", "TXT", "TXT"],
    "hover.label": ["释义", "釋義", "Glosses", "字義", "Gloses"],
    "hover.title": ["悬停显示拟音和释义", "懸停顯示擬音與釋義", "Show reading and meaning on hover", "ホバーで推定音と字義を表示", "Lecture et sens au survol"],
    "zoom.out": ["缩小", "縮小", "Zoom out", "縮小", "Zoom arrière"],
    "zoom.fitTitle": ["适应宽度", "符合寬度", "Fit to width", "幅に合わせる", "Ajuster à la largeur"],
    "zoom.in": ["放大", "放大", "Zoom in", "拡大", "Zoom avant"],
    "busy": ["识别中…", "辨識中…", "Recognizing…", "認識中…", "Reconnaissance…"],
    "busy.prep": ["准备中…", "準備中…", "Preparing…", "準備中…", "Préparation…"],
    "busy.queue": ["排队中，前面 {n} 页", "排隊中，前面 {n} 頁",
      { one: "Queued, {n} page ahead", other: "Queued, {n} pages ahead" }, "順番待ち（前に {n} ページ）",
      { one: "En attente, {n} page avant", other: "En attente, {n} pages avant" }],
    "busy.soon": ["即将开始…", "即將開始…", "Starting…", "まもなく開始…", "Démarrage…"],
    "busy.running": ["识别中…", "辨識中…", "Recognizing…", "認識中…", "Reconnaissance…"],
    "ocr.failed": ["识别失败", "辨識失敗", "Recognition failed", "認識に失敗しました", "La reconnaissance a échoué"],
    "ocr.retry": ["重新识别", "重新辨識", "Try again", "もう一度認識", "Relancer"],
    "img.failed": ["页面图像加载失败", "頁面影像載入失敗", "Couldn’t load the page image", "ページ画像を読み込めませんでした", "Impossible de charger l’image de la page"],

    /* ---- 识别结果列表 */
    "line.n": ["第 {n} 行", "第 {n} 行", "Line {n}", "{n} 行目", "Ligne {n}"],
    "lines.count": ["{n} 行 · {s} 秒", "{n} 行 · {s} 秒", { one: "{n} line · {s} s", other: "{n} lines · {s} s" },
      "{n} 行 · {s} 秒", { one: "{n} ligne · {s} s", other: "{n} lignes · {s} s" }],
    "lines.none": ["没有找到文字", "沒有找到文字", "No text found", "文字が見つかりません", "Aucun texte trouvé"],
    "line.vertical": ["（未识别）", "（未辨識）", "(not read)", "（未認識）", "(non lu)"],
    "toast.vertical": ["这一列没有识别，请重新上传", "這一列沒有辨識，請重新上傳", "This column wasn’t read. Upload the page again.",
      "この列は認識されていません。もう一度アップロードしてください", "Colonne non lue. Importez la page à nouveau."],
    "badge.confirm": ["✓ 已确认", "✓ 已確認", "✓ Confirmed", "✓ 確認済み", "✓ Confirmée"],
    "badge.correct": ["已改正", "已修正", "Corrected", "修正済み", "Corrigée"],
    "badge.bad": ["框有问题", "框有問題", "Bad box", "枠に問題あり", "Cadre erroné"],

    /* ---- 校对面板 */
    "ed.title": ["{n} / {total}", "{n} / {total}", "{n} / {total}", "{n} / {total}", "{n} / {total}"],
    "edbadge.confirm": ["已确认", "已確認", "Confirmed", "確認済み", "Confirmée"],
    "edbadge.correct": ["已改正", "已修正", "Corrected", "修正済み", "Corrigée"],
    "edbadge.bad": ["框错了", "框錯了", "Bad box", "枠の誤り", "Cadre erroné"],
    "ed.prev": ["上一行", "上一行", "Previous line", "前の行", "Ligne précédente"],
    "ed.next": ["下一行", "下一行", "Next line", "次の行", "Ligne suivante"],
    "ed.close": ["关闭", "關閉", "Close", "閉じる", "Fermer"],
    "lookup.summary": ["查字", "查字", "Look up", "字を検索", "Chercher"],
    "lookup.placeholder": ["拟音、汉义、English 或 U+17000", "擬音、漢義、English 或 U+17000", "Reading, Chinese, English or U+17000",
      "推定音・漢字・英語・U+17000", "Lecture, chinois, anglais ou U+17000"],
    "lookup.none": ["没有找到", "沒有找到", "No matches", "見つかりませんでした", "Aucun résultat"],
    "lookup.loadFailed": ["查字表加载失败", "查字表載入失敗", "Couldn’t load the character dictionary", "字書データを読み込めませんでした",
      "Impossible de charger le dictionnaire"],
    "lookup.filled": ["已填入 {c}", "已填入 {c}", "Inserted {c}", "{c} を入力しました", "{c} inséré"],
    "bad.btn": ["框错了", "框錯了", "Bad box", "枠の誤り", "Cadre erroné"],
    "confirm.btn": ["✓ 正确", "✓ 正確", "✓ Correct", "✓ 正しい", "✓ Correct"],
    "submit.btn": ["提交", "送出", "Submit", "送信", "Envoyer"],
    "chip.conf": ["把握 {p}", "把握 {p}", "Confidence {p}", "確信度 {p}", "Confiance {p}"],
    "chip.space": ["空格", "空格", "space", "空白", "espace"],
    "pop.title": ["模型认为可能是：", "模型認為可能是：", "The model suggests:", "モデルの候補：", "Le modèle propose :"],
    "pop.none": ["这个位置没有候选字", "這個位置沒有候選字", "No candidates for this position", "この位置には候補がありません", "Aucun candidat à cette position"],
    "pop.del": ["删除这个字", "刪除這個字", "Delete it", "この文字を削除", "Supprimer"],
    "pop.look": ["查字替换…", "查字替換…", "Look up a replacement…", "検索して置き換え…", "Chercher un remplaçant…"],
    "text.empty": ["文字不能为空；如果这里不是一行文字，请点“{@bad.btn}”", "文字不能空白；如果這裡不是一行文字，請點「{@bad.btn}」",
      "The text can’t be empty. If this isn’t a line of text, click “{@bad.btn}”.", "テキストは空にできません。1 行の文字でない場合は「{@bad.btn}」を押してください。",
      "Le texte ne peut pas être vide. Si ce n’est pas une ligne de texte, cliquez sur « {@bad.btn} »."],
    "toast.confirm": ["已确认，谢谢！", "已確認，謝謝！", "Confirmed, thank you!", "確認しました。ありがとうございます！", "Confirmé, merci !"],
    "toast.correct": ["已提交改正，谢谢！", "已送出修正，謝謝！", "Correction submitted, thank you!", "修正を送信しました。ありがとうございます！", "Correction envoyée, merci !"],
    "toast.bad": ["已标记，谢谢！", "已標記，謝謝！", "Flagged, thank you!", "報告しました。ありがとうございます！", "Signalé, merci !"],
    "page.doneMore": ["这一页校对完了，可以翻到下一页", "這一頁校對完了，可以翻到下一頁", "This page is done. On to the next one!",
      "このページの校正が終わりました。次のページへどうぞ", "Cette page est terminée, passez à la suivante"],
    "page.done": ["这一页校对完了", "這一頁校對完了", "This page is done", "このページの校正が終わりました", "Cette page est terminée"],
    "export.page": ["—— 第 {n} 页 ——", "—— 第 {n} 頁 ——", "—— Page {n} ——", "—— {n} ページ ——", "—— Page {n} ——"],
    "copied": ["已复制到剪贴板", "已複製到剪貼簿", "Copied to the clipboard", "クリップボードにコピーしました", "Copié dans le presse-papiers"],
    "copy.failed": ["复制失败，请用“{@download.txt}”", "複製失敗，請改用「{@download.txt}」", "Couldn’t copy. Use “{@download.txt}” instead.",
      "コピーできませんでした。「{@download.txt}」をお使いください", "Échec de la copie. Utilisez « {@download.txt} »."],
    "copy.failedPlain": ["复制失败", "複製失敗", "Couldn’t copy", "コピーできませんでした", "Échec de la copie"],

    /* ---- 逐字释义、悬停提示 */
    "gloss.title": ["释义", "釋義", "Glosses", "字義", "Gloses"],
    "gloss.count": ["{n} 个西夏字", "{n} 個西夏字", { one: "{n} Tangut character", other: "{n} Tangut characters" }, "西夏文字 {n} 字",
      { one: "{n} caractère tangoute", other: "{n} caractères tangoutes" }],
    "gloss.copy": ["复制", "複製", "Copy", "コピー", "Copier"],
    "gloss.copied": ["已复制 {n} 个字的拟音和释义", "已複製 {n} 個字的擬音與釋義",
      { one: "Copied the reading and gloss of {n} character", other: "Copied the readings and glosses of {n} characters" },
      "{n} 字分の推定音と字義をコピーしました",
      { one: "Lecture et glose de {n} caractère copiées", other: "Lectures et gloses de {n} caractères copiées" }],
    "gloss.empty": ["这一行没有西夏字", "這一行沒有西夏字", "No Tangut characters in this line", "この行には西夏文字がありません", "Aucun caractère tangoute dans cette ligne"],
    "gloss.missing": ["查字表里没有这个字", "查字表裡沒有這個字", "Not in the dictionary", "字書に収録されていません", "Absent du dictionnaire"],
    "gloss.loading": ["正在加载查字表…", "正在載入查字表…", "Loading the dictionary…", "字書を読み込んでいます…", "Chargement du dictionnaire…"],
    "gloss.header": ["字\t拟音\t汉义\t英义", "字\t擬音\t漢義\t英義", "Character\tReading\tChinese gloss\tEnglish gloss",
      "字\t推定音\t中国語の字義\t英語の字義", "Caractère\tLecture\tGlose chinoise\tGlose anglaise"],

    /* ---- 提交前的同意书 */
    "consent.p": [
      "提交的行图和文字经审核后用于训练模型；上传的文件 {h} 小时后删除。",
      "送出的行圖與文字經審核後用於訓練模型；上傳的檔案 {h} 小時後刪除。",
      "Submitted line images and text are reviewed, then used to train the model. Uploaded files are deleted after {h} hours.",
      "送信した行の画像とテキストは審査のうえモデルの学習に使われます。アップロードしたファイルは {h} 時間後に削除されます。",
      "Les images de lignes et le texte envoyés sont vérifiés puis servent à entraîner le modèle. Les fichiers importés sont supprimés après {h} heures."],
    "consent.name": ["署名（可选）", "署名（選填）", "Name (optional)", "署名（任意）", "Nom (facultatif)"],
    "consent.cancel": ["取消", "取消", "Cancel", "キャンセル", "Annuler"],
    "consent.ok": ["同意并提交", "同意並送出", "Agree and submit", "同意して送信", "Accepter et envoyer"],

    /* ---- 网络与服务器错误（服务器只回中文，下面按原文对照翻译） */
    "err.server": ["服务器出错（{s}）", "伺服器發生錯誤（{s}）", "Server error ({s})", "サーバーエラー（{s}）", "Erreur du serveur ({s})"],
    "upload.failed": ["上传失败（{s}）", "上傳失敗（{s}）", "Upload failed ({s})", "アップロードに失敗しました（{s}）", "Échec de l’envoi ({s})"],
    "upload.network": ["上传失败，请检查网络", "上傳失敗，請檢查網路", "Upload failed. Check your connection.", "アップロードに失敗しました。ネットワークを確認してください",
      "Échec de l’envoi. Vérifiez votre connexion."],
    "srv.rate": ["操作太频繁，请稍后再试", "操作太頻繁，請稍後再試", "Too many requests. Please try again later.", "操作が多すぎます。しばらくしてからもう一度お試しください",
      "Trop de requêtes. Réessayez dans un moment."],
    "srv.ocrfail": ["识别失败：{e}", "辨識失敗：{e}", "Recognition failed: {e}", "認識に失敗しました：{e}", "Échec de la reconnaissance : {e}"],
    "srv.pdf": ["无法打开这个 PDF", "無法開啟這個 PDF", "Couldn’t open this PDF", "この PDF を開けません", "Impossible d’ouvrir ce PDF"],
    "srv.pdfpages": ["PDF 页数须在 1–{n} 之间", "PDF 頁數須在 1–{n} 之間", "The PDF must have between 1 and {n} pages", "PDF のページ数は 1〜{n} にしてください",
      "Le PDF doit compter entre 1 et {n} pages"],
    "srv.toobig": ["图片太大（超过 6000 万像素）", "圖片太大（超過 6000 萬像素）", "Image too large (over 60 megapixels)", "画像が大きすぎます（6000 万画素超）",
      "Image trop grande (plus de 60 mégapixels)"],
    "srv.badfile": ["无法识别的文件。请上传 PNG、JPG、WebP、TIFF 图片或 PDF", "無法辨識的檔案。請上傳 PNG、JPG、WebP、TIFF 圖片或 PDF",
      "Unrecognized file. Please upload a PNG, JPG, WebP or TIFF image, or a PDF.", "対応していないファイルです。PNG・JPG・WebP・TIFF の画像または PDF をアップロードしてください",
      "Fichier non reconnu. Importez une image PNG, JPG, WebP ou TIFF, ou un PDF."],
    "srv.toolarge": ["文件超过 {n} MB；可以先把需要的几页另存为一个小 PDF", "檔案超過 {n} MB；可以先把需要的幾頁另存成一個小 PDF",
      "The file is over {n} MB. Try saving just the pages you need as a smaller PDF.", "ファイルが {n} MB を超えています。必要なページだけを小さな PDF に保存し直してください",
      "Le fichier dépasse {n} Mo. Enregistrez seulement les pages utiles dans un PDF plus petit."],
    "srv.empty": ["空文件", "空檔案", "The file is empty", "空のファイルです", "Le fichier est vide"],
    "srv.expired": ["文件已过期或不存在，请重新上传", "檔案已過期或不存在，請重新上傳", "This file has expired or doesn’t exist. Please upload it again.",
      "ファイルの保存期間が過ぎたか、存在しません。もう一度アップロードしてください", "Ce fichier a expiré ou n’existe pas. Importez-le à nouveau."],
    "srv.nopage": ["没有这一页", "沒有這一頁", "No such page", "このページはありません", "Cette page n’existe pas"],
    "srv.busy": ["排队的人太多，请过几分钟再试", "排隊的人太多，請過幾分鐘再試", "The queue is full. Please try again in a few minutes.",
      "順番待ちが混み合っています。数分後にもう一度お試しください", "La file d’attente est pleine. Réessayez dans quelques minutes."],
    "srv.myqueue": ["你已有 {n} 页在排队，请等它们完成", "你已有 {n} 頁在排隊，請等它們完成",
      { one: "You already have {n} page in the queue. Please wait for it to finish.", other: "You already have {n} pages in the queue. Please wait for them to finish." },
      "すでに {n} ページが順番待ちです。終わるまでお待ちください",
      { one: "Vous avez déjà {n} page en file d’attente. Attendez qu’elle soit traitée.", other: "Vous avez déjà {n} pages en file d’attente. Attendez qu’elles soient traitées." }],
    "srv.notyet": ["这一页还没有识别", "這一頁還沒有辨識", "This page hasn’t been recognized yet", "このページはまだ認識されていません", "Cette page n’a pas encore été reconnue"],
    "srv.noimg": ["页面图像还没有生成", "頁面影像還沒有產生", "The page image isn’t ready yet", "ページ画像はまだ生成されていません", "L’image de la page n’est pas encore prête"],
    "srv.consent": ["需要先同意把提交的行图和文字用于模型训练", "需要先同意將送出的行圖與文字用於模型訓練",
      "You need to agree to your submitted line images and text being used for model training", "送信する行の画像とテキストをモデルの学習に使うことへの同意が必要です",
      "Vous devez accepter que les images de lignes et le texte envoyés servent à entraîner le modèle"],
    "srv.noline": ["没有这一行", "沒有這一行", "No such line", "この行はありません", "Cette ligne n’existe pas"],
    "srv.badreq": ["请求内容不完整或格式不对", "請求內容不完整或格式不正確", "The request was incomplete or malformed", "リクエストの内容が不完全か、形式が正しくありません",
      "Requête incomplète ou mal formée"],
  };

  /* 服务器返回的中文错误 → 译文键（参数从原文里取） */
  const SERVER = [
    [/^操作太频繁/, "srv.rate"],
    [/^识别失败：(.+)$/, "srv.ocrfail", "e"],
    [/^识别失败$/, "ocr.failed"],
    [/^无法打开这个 PDF/, "srv.pdf"],
    [/^PDF 页数须在 1–(\d+)/, "srv.pdfpages", "n"],
    [/^图片太大/, "srv.toobig"],
    [/^无法识别的文件/, "srv.badfile"],
    [/^文件超过 (\d+) MB/, "srv.toolarge", "n"],
    [/^空文件/, "srv.empty"],
    [/^文件已过期或不存在/, "srv.expired"],
    [/^没有这一页/, "srv.nopage"],
    [/^排队的人太多/, "srv.busy"],
    [/^你已有 (\d+) 页在排队/, "srv.myqueue", "n"],
    [/^这一页还没有识别/, "srv.notyet"],
    [/^页面图像还没有生成/, "srv.noimg"],
    [/^需要先同意/, "srv.consent"],
    [/^没有这一行/, "srv.noline"],
    [/^改正后的文字不能为空/, "text.empty"],
    [/^请求内容不完整/, "srv.badreq"],
  ];

  /* ---------------------------------------------------------------- 选语言：网址 ?lang= > 上次选的 > 浏览器语言 > 英文 */
  function norm(s) {
    s = String(s || "").toLowerCase();
    if (/^zh-(tw|hk|mo|hant)/.test(s)) return "zh-TW";
    if (/^zh\b/.test(s)) return "zh-CN";
    return ["en", "ja", "fr"].find((l) => s === l || s.startsWith(l + "-")) || null;
  }
  const saved = { get() { try { return localStorage.getItem("tocr.lang"); } catch { return null; } },
                  set(v) { try { localStorage.setItem("tocr.lang", v); } catch { /* 隐私模式 */ } } };
  const query = new URLSearchParams(location.search).get("lang");
  let lang = [query, saved.get(), ...(navigator.languages || [navigator.language])].map(norm).find(Boolean) || "en";
  let idx = CODES.indexOf(lang), plural = new Intl.PluralRules(lang);

  function t(key, p = {}) {
    const row = D[key];
    if (!row) return key;
    let s = row[idx] ?? row[0];
    if (typeof s === "object") s = s[plural.select(p.n ?? 0)] ?? s.other;
    if (lang === "fr") s = s.replace(/ ([?!;:»])/g, " $1").replace(/« /g, "« ");
    return s.replace(/\{@([\w.]+)\}/g, (_, k) => t(k))
      .replace(/\{(\w+)\}/g, (m, k) => (k in p ? (typeof p[k] === "number" ? p[k].toLocaleString(lang) : p[k]) : m));
  }
  function server(msg) {
    for (const [re, key, name] of SERVER) {
      const m = re.exec(msg || "");
      if (m) return t(key, name ? { [name]: name === "n" ? +m[1] : m[1] } : {});
    }
    return msg;
  }

  /* 记下元素用的键和参数，换语言时 apply() 照着重填；key 为 null 时清空 */
  function put(el, key, args, html = false) {
    el.removeAttribute("data-i18n");
    el.removeAttribute("data-i18n-html");
    el.removeAttribute("data-i18n-args");
    if (!key) { el.textContent = ""; return; }
    el.setAttribute(html ? "data-i18n-html" : "data-i18n", key);
    if (args) el.setAttribute("data-i18n-args", JSON.stringify(args));
    if (html) el.innerHTML = t(key, args); else el.textContent = t(key, args);
  }
  const putHtml = (el, key, args) => put(el, key, args, true);
  const argsOf = (el) => { try { return JSON.parse(el.getAttribute("data-i18n-args") || "{}"); } catch { return {}; } };

  function apply(root = document) {
    root.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.getAttribute("data-i18n"), argsOf(el)); });
    root.querySelectorAll("[data-i18n-html]").forEach((el) => { el.innerHTML = t(el.getAttribute("data-i18n-html"), argsOf(el)); });
    for (const a of ["title", "placeholder", "aria-label"]) {
      root.querySelectorAll(`[data-i18n-${a}]`).forEach((el) => el.setAttribute(a, t(el.getAttribute(`data-i18n-${a}`))));
    }
  }

  function setLang(l, remember = false) {
    if (!CODES.includes(l)) return;
    lang = l;
    idx = CODES.indexOf(l);
    plural = new Intl.PluralRules(l);
    if (remember) {
      saved.set(l);
      if (query) {                                   // 从菜单换过语言，网址里的 ?lang= 就不该再管下次打开
        const u = new URL(location.href);
        u.searchParams.delete("lang");
        history.replaceState(history.state, "", u);
      }
    }
    document.documentElement.lang = l;
    document.title = t("meta.title");
    apply();
    document.dispatchEvent(new CustomEvent("langchange", { detail: l }));
  }

  /* ---------------------------------------------------------------- 右上角的 Language 菜单 */
  function initMenu() {
    const wrap = document.getElementById("lang");
    if (!wrap) return;
    const btn = document.getElementById("langBtn"), menu = document.getElementById("langMenu");
    menu.innerHTML = LANGS.map(([c, name]) => `<button type="button" role="menuitemradio" lang="${c}" data-lang="${c}">${name}</button>`).join("");
    const items = [...menu.querySelectorAll("[data-lang]")];
    const mark = () => items.forEach((b) => b.setAttribute("aria-checked", String(b.dataset.lang === lang)));
    const open = (focus) => {
      menu.hidden = false;
      btn.setAttribute("aria-expanded", "true");
      if (focus) (items.find((b) => b.dataset.lang === lang) || items[0]).focus();
    };
    const close = (refocus) => {
      if (menu.hidden) return;
      menu.hidden = true;
      btn.setAttribute("aria-expanded", "false");
      if (refocus) btn.focus();
    };
    btn.addEventListener("click", (e) => (menu.hidden ? open(e.detail === 0) : close(false)));   // detail 为 0 是键盘按的
    menu.addEventListener("click", (e) => {
      const b = e.target.closest("[data-lang]");
      if (!b) return;
      close(true);
      if (b.dataset.lang !== lang) setLang(b.dataset.lang, true);
      else saved.set(lang);
    });
    wrap.addEventListener("keydown", (e) => {
      if (menu.hidden) {
        if (e.key === "ArrowDown" && e.target === btn) { e.preventDefault(); open(true); }
        return;
      }
      const i = items.indexOf(document.activeElement), n = items.length;
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(true); }
      else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        const d = e.key === "ArrowDown" ? 1 : -1;
        items[i < 0 ? (d > 0 ? 0 : n - 1) : (i + d + n) % n].focus();
      } else if (e.key === "Home" || e.key === "End") { e.preventDefault(); items[e.key === "Home" ? 0 : n - 1].focus(); }
      else if (e.key === "Tab") close(false);
    });
    document.addEventListener("mousedown", (e) => { if (!wrap.contains(e.target)) close(false); });
    document.addEventListener("langchange", mark);
    mark();
  }

  window.I18N = { get lang() { return lang; }, langs: LANGS, t, put, putHtml, apply, setLang, server };

  /* 非简体中文界面：页面里写死的是简体中文，译好之前先不显示（脚本没加载成功也最多藏 2 秒） */
  document.documentElement.lang = lang;
  if (lang !== "zh-CN") {
    document.documentElement.classList.add("i18n-wait");
    setTimeout(() => document.documentElement.classList.remove("i18n-wait"), 2000);
  }
  document.addEventListener("DOMContentLoaded", () => {
    initMenu();
    setLang(lang);
    document.documentElement.classList.remove("i18n-wait");
  });
})();
