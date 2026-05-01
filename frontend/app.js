document.addEventListener('DOMContentLoaded', () => {
    const API_URL = 'http://localhost:8000';
    
    const form = document.getElementById('predictionForm');
    const proteinSelect = document.getElementById('proteinSelect');
    const predictBtn = document.getElementById('predictBtn');
    const btnText = document.querySelector('.btn-text');
    const spinner = document.getElementById('loadingSpinner');
    const resultCard = document.getElementById('resultCard');
    const resProtein = document.getElementById('resProtein');
    const resScore = document.getElementById('resScore');

    // Create an error banner element
    const errorBanner = document.createElement('div');
    errorBanner.className = 'error-banner hidden';
    errorBanner.style.color = '#ff6b6b';
    errorBanner.style.backgroundColor = 'rgba(255, 107, 107, 0.1)';
    errorBanner.style.padding = '10px';
    errorBanner.style.borderRadius = '8px';
    errorBanner.style.marginTop = '15px';
    errorBanner.style.fontSize = '0.9rem';
    errorBanner.style.textAlign = 'center';
    form.appendChild(errorBanner);

    function showError(message) {
        errorBanner.textContent = message;
        errorBanner.classList.remove('hidden');
    }

    function hideError() {
        errorBanner.classList.add('hidden');
        errorBanner.textContent = '';
    }

    // Fetch proteins on load
    async function fetchProteins() {
        try {
            const response = await fetch(`${API_URL}/proteins`);
            if (!response.ok) throw new Error('Failed to fetch proteins');
            
            const proteins = await response.json();
            populateProteinSelect(proteins);
        } catch (error) {
            console.error('Error fetching proteins:', error);
            proteinSelect.innerHTML = '<option value="" disabled>Error loading targets. Ensure backend is running.</option>';
        }
    }

    function populateProteinSelect(proteins) {
        if (proteins.length === 0) {
            proteinSelect.innerHTML = '<option value="" disabled selected>No .pt files found in backend/proteins/</option>';
            return;
        }

        proteinSelect.innerHTML = '<option value="" disabled selected>Select a target protein...</option>';
        proteins.forEach(protein => {
            const option = document.createElement('option');
            option.value = protein.id;
            option.textContent = protein.name;
            proteinSelect.appendChild(option);
        });
    }

    // Handle form submission
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        hideError();
        
        const smiles = document.getElementById('smilesInput').value.trim();
        const proteinId = proteinSelect.value;

        if (!smiles || !proteinId) {
            showError("Please enter a SMILES string and select a protein.");
            return;
        }

        // Set loading state
        setLoadingState(true);
        resultCard.classList.add('hidden');

        try {
            const response = await fetch(`${API_URL}/predict`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ smiles, protein_id: proteinId })
            });

            if (!response.ok) {
                const errorData = await response.json();
                // We expect RDKit invalid smiles to throw a 400
                throw new Error(errorData.detail || 'Prediction failed due to server error');
            }

            const data = await response.json();
            displayResult(data);
        } catch (error) {
            console.error('Prediction error:', error);
            showError(`Error: ${error.message}`);
        } finally {
            setLoadingState(false);
        }
    });

    function setLoadingState(isLoading) {
        predictBtn.disabled = isLoading;
        if (isLoading) {
            btnText.textContent = 'Processing Inference...';
            spinner.classList.remove('hidden');
        } else {
            btnText.textContent = 'Run Neural Inference';
            spinner.classList.add('hidden');
        }
    }

    function displayResult(data) {
        // Create an animated counter effect for the score
        // We use the ID to show the name
        resProtein.textContent = data.protein_id; 
        resScore.textContent = '0.00';
        
        resultCard.classList.remove('hidden');

        // Simple counter animation
        const targetScore = data.affinity;
        const duration = 1000;
        const frames = 60;
        const step = targetScore / frames;
        let currentScore = 0;
        
        const timer = setInterval(() => {
            currentScore += step;
            if (currentScore >= targetScore) {
                currentScore = targetScore;
                clearInterval(timer);
            }
            resScore.textContent = currentScore.toFixed(2);
        }, duration / frames);
    }

    // Initialize
    fetchProteins();
});
