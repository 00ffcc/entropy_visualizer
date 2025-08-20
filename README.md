# Token Metrics Visualizer

This is a web-based tool to visualize token-level metrics from Hugging Face language models. It provides insights into the model's predictions by showing entropy and Earth Mover's Distance (EMD) for each token in a sequence.

## Features

-   **Interactive Visualization:** See token-level metrics directly on the text.
-   **Entropy and EMD:**  Simultaneously view both entropy and EMD to get a comprehensive understanding of the model's uncertainty.
-   **Top-K Predictions:** Click on any token to see the model's top predicted next tokens in a word cloud and a list.
-   **Cosine Similarity:** The list of top-K predictions also shows the cosine similarity between the embedding of the actual next token and the predicted tokens.
-   **Hugging Face Integration:** Supports any causal language model available on the Hugging Face Hub.
-   **Generation Mode:**  Analyze the model's own generated text.

## Setup

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd entropy_visualizer
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the application:**
    ```bash
    python app.py
    ```

4.  Open your browser and navigate to `http://127.0.0.1:5001`.

## How to Use

1.  **Enter a model name:**  Provide the name of a Hugging Face model (e.g., `gpt2`, `distilgpt2`).
2.  **Provide input text:**  Enter the text you want to analyze in the JSON message format.
3.  **Toggle Generation Mode:**  Check the "Generation Mode" switch to have the model generate text and analyze that.
4.  **Analyze:** Click the "Analyze" button.
5.  **View Results:** The tool will display the input text with each token colored by its entropy and EMD.
6.  **Inspect Tokens:** Click on a token to open a modal with the top-K predictions, their probabilities, cosine similarities, and a word cloud visualization.
