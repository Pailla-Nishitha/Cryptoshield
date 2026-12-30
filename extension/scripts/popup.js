// Load stats and alerts when popup opens
document.addEventListener('DOMContentLoaded', async () => {
  await loadStats();
  await loadAlerts();
  
  const checkBtn = document.getElementById('check-btn');
  const walletInput = document.getElementById('wallet-input');
  
  checkBtn.addEventListener('click', checkWallet);
  walletInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') checkWallet();
  });
});

async function loadStats() {
  try {
    const stats = await chrome.runtime.sendMessage({ type: 'GET_STATS' });
    document.getElementById('stat-total').textContent = stats.total;
    document.getElementById('stat-unread').textContent = stats.unread;
  } catch (err) {
    console.error('Failed to load stats:', err);
  }
}

async function loadAlerts() {
  try {
    const alerts = await chrome.runtime.sendMessage({ type: 'GET_ALERTS' });
    const listEl = document.getElementById('alerts-list');
    
    if (alerts.length === 0) {
      listEl.innerHTML = '<div style="text-align: center; color: #94a3b8; padding: 12px;">No alerts yet!</div>';
      return;
    }
    
    listEl.innerHTML = alerts.slice(0, 10).map(alert => `
      <div class="alert-item ${alert.severity} ${alert.read ? 'read' : ''}">
        <div class="alert-title">${alert.title}</div>
        <div class="alert-time">${new Date(alert.timestamp).toLocaleString()}</div>
      </div>
    `).join('');
    
  } catch (err) {
    console.error('Failed to load alerts:', err);
  }
}

async function checkWallet() {
  const input = document.getElementById('wallet-input');
  const resultDiv = document.getElementById('check-result');
  
  const address = input.value.trim();
  if (!address) {
    resultDiv.textContent = 'Please enter a wallet address!';
    resultDiv.className = 'result-section warning';
    resultDiv.classList.remove('hidden');
    return;
  }
  
  resultDiv.textContent = 'Checking...';
  resultDiv.className = 'result-section';
  resultDiv.classList.remove('hidden');
  
  try {
    const result = await chrome.runtime.sendMessage({
      type: 'CHECK_WALLET',
      address: address
    });
    
    if (result.isBlacklisted) {
      resultDiv.innerHTML = `
        <h3 style="color: #ef4444; margin-bottom: 8px;">⚠️ CRITICAL: Wallet is BLACKLISTED!</h3>
        <p><strong>Category:</strong> ${result.matches.map(m => m.category).join(', ')}</p>
        <p><strong>Source:</strong> ${result.matches.map(m => m.source).join(', ')}</p>
      `;
      resultDiv.className = 'result-section danger';
    } else if (result.riskScore > 50) {
      resultDiv.innerHTML = `
        <h3 style="color: #f59e0b; margin-bottom: 8px;">⚠️ WARNING: High Risk Wallet!</h3>
        <p><strong>Risk Score:</strong> ${result.riskScore}</p>
      `;
      resultDiv.className = 'result-section warning';
    } else {
      resultDiv.innerHTML = `
        <h3 style="color: #10b981; margin-bottom: 8px;">✅ Wallet looks safe!</h3>
        <p><strong>Risk Score:</strong> ${result.riskScore || 0}</p>
      `;
      resultDiv.className = 'result-section success';
    }
    
  } catch (error) {
    resultDiv.textContent = 'Error checking wallet. Please try again.';
    resultDiv.className = 'result-section warning';
    console.error(error);
  }
}
