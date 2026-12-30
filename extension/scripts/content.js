// Crypto wallet address regex patterns
const WALLET_PATTERNS = {
  bitcoin: /\b([13][a-km-zA-HJ-NP-Z1-9]{25,34}|bc1[a-zA-Z0-9]{39,59})\b/g,
  ethereum: /\b(0x[a-fA-F0-9]{40})\b/g,
};

const checkedAddresses = new Set();

// Function to extract wallet addresses from text
function extractWallets(text) {
  const wallets = new Set();
  Object.values(WALLET_PATTERNS).forEach(pattern => {
    let match;
    while ((match = pattern.exec(text)) !== null) {
      wallets.add(match[0].toLowerCase());
    }
  });
  return Array.from(wallets);
}

// Function to check a wallet address
async function checkWallet(address) {
  if (checkedAddresses.has(address)) return null;
  checkedAddresses.add(address);

  try {
    const response = await chrome.runtime.sendMessage({
      type: 'CHECK_WALLET',
      address: address
    });
    return response;
  } catch (error) {
    console.error('Error checking wallet:', error);
    return null;
  }
}

// Create warning element
function createWarningElement(address, details) {
  const warningDiv = document.createElement('div');
  warningDiv.className = 'cryptoshield-warning';
  let severityColor = '#f59e0b';
  let severityText = 'Warning';
  
  if (details.isBlacklisted) {
    severityColor = '#ef4444';
    severityText = 'Critical';
  }
  
  warningDiv.innerHTML = `
    <div class="warning-header">
      <span class="warning-icon">⚠️</span>
      <span class="warning-title">${severityText}: Suspicious Wallet Address</span>
    </div>
    <div class="warning-address">
      <strong>Address:</strong> ${address}
    </div>
    <div class="warning-details">
      ${details.matches.length > 0 
        ? `<strong>Risk:</strong> ${details.matches.map(m => m.category).join(', ')}`
        : '<strong>Alert:</strong> Potential suspicious activity'
      }
    </div>
  `;
  warningDiv.style.cssText = `
    position: fixed;
    top: 20px;
    right: 20px;
    background: ${severityColor}dd;
    color: white;
    padding: 16px;
    border-radius: 8px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    z-index: 999999;
    max-width: 400px;
    font-family: Arial, sans-serif;
  `;
  
  const closeBtn = document.createElement('button');
  closeBtn.textContent = '×';
  closeBtn.style.cssText = `
    position: absolute;
    top: 8px;
    right: 12px;
    background: none;
    border: none;
    color: white;
    font-size: 20px;
    cursor: pointer;
  `;
  closeBtn.onclick = () => warningDiv.remove();
  warningDiv.appendChild(closeBtn);
  
  document.body.appendChild(warningDiv);
  
  // Auto remove after 10 seconds
  setTimeout(() => {
    if (document.body.contains(warningDiv)) {
      warningDiv.style.transition = 'opacity 0.5s ease';
      warningDiv.style.opacity = '0';
      setTimeout(() => warningDiv.remove(), 500);
    }
  }, 10000);
}

// Scan page for wallets
async function scanPage() {
  const allText = document.body.innerText;
  const wallets = extractWallets(allText);

  for (const address of wallets) {
    const result = await checkWallet(address);
    if (result && (result.isBlacklisted || result.riskScore > 50)) {
      createWarningElement(address, result);
    }
  }
}

// Check for new content (e.g., dynamic updates)
const observer = new MutationObserver(() => {
  scanPage();
});

observer.observe(document.body, {
  childList: true,
  subtree: true
});

// Initial scan when page loads
window.addEventListener('load', () => {
  scanPage();
});
