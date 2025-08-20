document.addEventListener('DOMContentLoaded', () => {
    const analyzeBtn = document.getElementById('analyzeBtn');
    const messagesInput = document.getElementById('messages');
    const modelNameInput = document.getElementById('modelName');
    const generateSwitch = document.getElementById('generateSwitch');
    const generationParamsDiv = document.getElementById('generation-params');
    
    const resultEntropyContainer = document.getElementById('result-entropy-container');
    const resultENTROPY = document.getElementById('result-entropy');
    const resultEmdContainer = document.getElementById('result-emd-container');
    const resultEMD = document.getElementById('result-emd');
    const loadingDiv = document.getElementById('loading');
    
    const modal = document.getElementById('modal');
    const modalTitle = document.getElementById('modalTitle');
    const closeBtn = document.querySelector('.close-btn');
    const topKList = document.getElementById('topKList');

    let currentData = null;

    messagesInput.value = JSON.stringify([{"role": "user", "content": "Hello, my name is"}], null, 2);

    generateSwitch.addEventListener('change', () => {
        generationParamsDiv.classList.toggle('hidden', !generateSwitch.checked);
    });

    analyzeBtn.addEventListener('click', async () => {
        const messagesStr = messagesInput.value.trim();
        const modelName = modelNameInput.value.trim();
        const generate = generateSwitch.checked;

        if (!messagesStr) {
            alert('Please enter messages in JSON format.');
            return;
        }

        try {
            JSON.parse(messagesStr);
        } catch (e) {
            alert('Invalid JSON format in messages input.');
            return;
        }

        resultENTROPY.innerHTML = '';
        resultEMD.innerHTML = '';
        resultEntropyContainer.classList.add('hidden');
        resultEmdContainer.classList.add('hidden');
        loadingDiv.classList.remove('hidden');
        
        const body = {
            messages: messagesStr, 
            model_name: modelName, 
            generate: generate,
            top_k: 15 
        };

        if (generate) {
            body.max_new_tokens = parseInt(document.getElementById('maxNewTokens').value, 10);
            body.temperature = parseFloat(document.getElementById('temperature').value);
            body.gen_top_k = parseInt(document.getElementById('genTopK').value, 10);
        }

        try {
            const response = await fetch('/api/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(body)
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error || `HTTP error! status: ${response.status}`);
            }

            currentData = await response.json();
            displayResults(currentData);

        } catch (error) {
            resultENTROPY.innerHTML = `<p style="color: red;">Error: ${error.message}</p>`;
        } finally {
            loadingDiv.classList.add('hidden');
        }
    });

    function displayResults(data) {
        resultEntropyContainer.classList.remove('hidden');
        resultEmdContainer.classList.remove('hidden');
        renderTokens(data, 'entropy', resultENTROPY);
        renderTokens(data, 'emd', resultEMD);
    }

    function renderTokens(data, metric, container) {
        if (!data) return;

        container.innerHTML = '';
        const values = data[metric];

        let normalizedValues = values;
        if (metric === 'emd') {
            const maxEmd = Math.max(...values);
            if (maxEmd > 0) {
                normalizedValues = values.map(v => v / maxEmd);
            }
        }

        data.tokens.forEach((token, index) => {
            const tokenSpan = document.createElement('span');
            const formattedToken = String(token).replace(/</g, "&lt;").replace(/>/g, "&gt;");
            tokenSpan.innerHTML = formattedToken.replace(/\n/g, '\u21B5').replace(/ /g, '\u00A0');
            tokenSpan.className = 'token';
            
            const value = normalizedValues[index];
            const hue = 120 * (1 - value);
            tokenSpan.style.backgroundColor = `hsl(${hue}, 90%, 80%)`;
            
            tokenSpan.dataset.index = index;
            tokenSpan.addEventListener('click', () => showModalForToken(index));
            container.appendChild(tokenSpan);
        });
    }

    function showModalForToken(index) {
        if (!currentData || !currentData.top_k_data[index]) return;

        const tokenText = String(currentData.tokens[index]).replace(/</g, "&lt;").replace(/>/g, "&gt;");
        const topKData = currentData.top_k_data[index];
        
        modalTitle.innerHTML = `Probability Distribution for Token: "<strong>${tokenText}</strong>"`;

        topKList.innerHTML = '';
        topKData.forEach(item => {
            const li = document.createElement('li');
            const tokenText = String(item.token).replace(/</g, "&lt;").replace(/>/g, "&gt;");
            
            const probPercent = (parseFloat(item.prob) * 100).toFixed(2);
            const cosineSim = parseFloat(item.cosine_sim);

            const simBarWidth = (cosineSim + 1) / 2 * 100;
            const simHue = 120 * ((cosineSim + 1) / 2);

            li.innerHTML = `
                <span class="token-text">${tokenText}</span>
                <div class="metrics">
                    <span class="prob">${probPercent}%</span>
                    <div class="sim-bar-container">
                        <div class="sim-bar" style="width: ${simBarWidth}%; background-color: hsl(${simHue}, 90%, 60%);"></div>
                    </div>
                    <span class="sim-value">${cosineSim.toFixed(4)}</span>
                </div>
            `;
            topKList.appendChild(li);
        });

        modal.classList.remove('hidden');
    }

    closeBtn.addEventListener('click', () => {
        modal.classList.add('hidden');
    });

    window.addEventListener('click', (event) => {
        if (event.target === modal) {
            modal.classList.add('hidden');
        }
    });
});
