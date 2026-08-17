// Load exam results
async function loadResults() {
    try {
        const response = await fetch('/get_results');
        const results = await response.json();
        const tbody = document.getElementById('results-body');
        tbody.innerHTML = '';
        results.forEach(r => {
            tbody.innerHTML += `<tr>
                <td>${r[1]}</td>
                <td>${r[2]}/${r[3]}</td>
                <td>${r[4]}</td>
                <td>${r[5]}</td>
            </tr>`;
        });
    } catch (err) {
        alert('Error loading results: ' + err.message);
    }
}

// Load violations
async function loadViolations() {
    try {
        const response = await fetch('/get_violations');
        const violations = await response.json();
        const tbody = document.getElementById('violations-body');
        tbody.innerHTML = '';
        violations.forEach(v => {
            tbody.innerHTML += `<tr>
                <td>${v[1]}</td>
                <td>${v[2]}</td>
                <td>${v[3]}</td>
            </tr>`;
        });
    } catch (err) {
        alert('Error loading violations: ' + err.message);
    }
}
