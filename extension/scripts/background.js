const BACKEND_URL = 'http://localhost:3000';

// Listen for messages from content scripts or popup
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  switch (message.type) {
    case 'CHECK_WALLET':
      checkWalletWithBackend(message.address).then(sendResponse);
      return true; // Keep channel open for async response
    case 'GET_ALERTS':
      getAlerts().then(sendResponse);
      return true;
    case 'GET_STATS':
      getStats().then(sendResponse);
      return true;
  }
});

// Function to check wallet against backend
async function checkWalletWithBackend(address) {
  try {
    const response = await fetch(`${BACKEND_URL}/api/threat-intel/check-wallet?address=${encodeURIComponent(address)}`);
    const data = await response.json();
    return data;
  } catch (error) {
    console.error('Backend check failed:', error);
    return { isBlacklisted: false, matches: [], riskScore: 0 };
  }
}

async function getAlerts() {
  try {
    const response = await fetch(`${BACKEND_URL}/api/alerts`);
    const data = await response.json();
    return data;
  } catch (error) {
    console.error('Failed to get alerts:', error);
    return [];
  }
}

async function getStats() {
  try {
    const response = await fetch(`${BACKEND_URL}/api/alerts/stats`);
    const data = await response.json();
    return data;
  } catch (error) {
    console.error('Failed to get stats:', error);
    return { total: 0, unread: 0 };
  }
}

// Optional: Update badge text with unread count
async function updateBadge() {
  const stats = await getStats();
  if (stats.unread > 0) {
    chrome.action.setBadgeText({ text: String(stats.unread) });
    chrome.action.setBadgeBackgroundColor({ color: '#ef4444' });
  } else {
    chrome.action.setBadgeText({ text: '' });
  }
}

// Initial badge update
updateBadge();

// Periodically update badge (every 30s)
setInterval(updateBadge, 30000);
