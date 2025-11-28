async function uploadVideo() {
    let fileInput = document.getElementById("videoInput");
    if (fileInput.files.length === 0) {
        alert("Hãy chọn video!");
        return;
    }

    let form = new FormData();
    form.append("file", fileInput.files[0]);

    let resultBox = document.getElementById("resultBox");
    resultBox.textContent = "⏳ Đang phân tích...";

    let res = await fetch("/predict", {
        method: "POST",
        body: form
    });

    let data = await res.json();

    if (data.status === "success") {
        let txt = "";
        for (let key in data.scores) {
            txt += `${key}: ${data.scores[key].toFixed(3)}\n`;
        }
        resultBox.textContent = txt;
    } else {
        resultBox.textContent = "Lỗi: " + data.message;
    }
}
