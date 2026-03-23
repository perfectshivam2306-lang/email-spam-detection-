async function checkSpam() {
    const message = document.getElementById("message").value;
    const resultDiv = document.getElementById("result");
    const confidenceDiv = document.getElementById("confidence");
    const outputBox = document.getElementById("output");
    const loader = document.getElementById("loader");

    // Validation
    if (message.trim() === "") {
        alert("Please enter a message!");
        return;
    }

    // Show loader
    loader.classList.remove("hidden");
    outputBox.classList.add("hidden");

    try {
        const response = await fetch("http://127.0.0.1:5000/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ message: message })
        });

        const data = await response.json();

        // Hide loader
        loader.classList.add("hidden");
        outputBox.classList.remove("hidden");

        if (data.error) {
            resultDiv.innerText = "Error!";
            confidenceDiv.innerText = data.error;
            return;
        }

        // Show result
        resultDiv.innerText = data.prediction;

        if (data.prediction === "Spam") {
            resultDiv.style.color = "#ff4d4d";
        } else {
            resultDiv.style.color = "#4dff88";
        }

        confidenceDiv.innerText = "Confidence: " + data.confidence;

    } catch (error) {
        loader.classList.add("hidden");
        alert("Server error. Make sure backend is running.");
    }
}