class AlertManager {
  constructor() {
    this.alerts = [];
    this.subscribers = [];
    this.config = {
      email: { enabled: false, recipients: [] },
      sms: { enabled: false, recipients: [] },
      push: { enabled: false, subscribers: [] }
    };
  }

  generateAlert(data) {
    const alert = {
      id: Date.now() + Math.random().toString(36).substr(2, 9),
      timestamp: new Date().toISOString(),
      type: data.type, // 'suspicious_transaction', 'malicious_wallet', 'social_scam'
      severity: data.severity || 'medium',
      title: data.title,
      description: data.description,
      details: data.details,
      read: false,
      channels: data.channels || ['dashboard']
    };

    this.alerts.unshift(alert);
    this.notifySubscribers(alert);
    this.sendNotifications(alert);
    
    return alert;
  }

  notifySubscribers(alert) {
    this.subscribers.forEach(sub => {
      if (typeof sub === 'function') {
        sub(alert);
      }
    });
  }

  sendNotifications(alert) {
    alert.channels.forEach(channel => {
      switch (channel) {
        case 'email':
          if (this.config.email.enabled) {
            this.sendEmailNotification(alert);
          }
          break;
        case 'sms':
          if (this.config.sms.enabled) {
            this.sendSmsNotification(alert);
          }
          break;
        case 'push':
          if (this.config.push.enabled) {
            this.sendPushNotification(alert);
          }
          break;
        case 'dashboard':
        default:
          // Dashboard notifications handled via real-time
          break;
      }
    });
  }

  sendEmailNotification(alert) {
    console.log(`[EMAIL ALERT] Sending to ${this.config.email.recipients.join(', ')}:`, alert.title);
    // In a real implementation, this would connect to an email service like SendGrid, Mailgun, etc.
  }

  sendSmsNotification(alert) {
    console.log(`[SMS ALERT] Sending to ${this.config.sms.recipients.join(', ')}:`, alert.title);
    // In a real implementation, this would connect to an SMS service like Twilio, Plivo, etc.
  }

  sendPushNotification(alert) {
    console.log(`[PUSH ALERT] Sending to ${this.config.push.subscribers.length} subscribers:`, alert.title);
    // In a real implementation, this would use push notification services like Firebase Cloud Messaging, OneSignal, etc.
  }

  markAsRead(alertId) {
    const alert = this.alerts.find(a => a.id === alertId);
    if (alert) {
      alert.read = true;
    }
    return alert;
  }

  markAllAsRead() {
    this.alerts.forEach(a => a.read = true);
    return this.alerts;
  }

  getAlerts(options = {}) {
    let filtered = [...this.alerts];
    
    if (options.read !== undefined) {
      filtered = filtered.filter(a => a.read === options.read);
    }
    
    if (options.severity) {
      filtered = filtered.filter(a => a.severity === options.severity);
    }
    
    if (options.type) {
      filtered = filtered.filter(a => a.type === options.type);
    }
    
    if (options.limit) {
      filtered = filtered.slice(0, options.limit);
    }
    
    return filtered;
  }

  getStats() {
    const total = this.alerts.length;
    const unread = this.alerts.filter(a => !a.read).length;
    const critical = this.alerts.filter(a => a.severity === 'critical' && !a.read).length;
    const high = this.alerts.filter(a => a.severity === 'high' && !a.read).length;
    const medium = this.alerts.filter(a => a.severity === 'medium' && !a.read).length;
    const low = this.alerts.filter(a => a.severity === 'low' && !a.read).length;
    
    return {
      total,
      unread,
      critical,
      high,
      medium,
      low
    };
  }

  subscribe(callback) {
    this.subscribers.push(callback);
  }
}

const alertManager = new AlertManager();

module.exports = alertManager;
