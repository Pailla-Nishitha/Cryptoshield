// Simple script to generate placeholder icons (requires canvas package)
// Run: npm install canvas && node generate-icons.js

const fs = require('fs');
const path = require('path');

// Check if canvas is available
let Canvas;
try {
  Canvas = require('canvas');
  console.log('Generating placeholder icons...');
} catch (e) {
  console.log('Canvas package not found. Skipping icon generation.');
  console.log('To generate icons, run: npm install canvas');
  process.exit(0);
}

const sizes = [16, 48, 128];
const iconsDir = path.join(__dirname, 'icons');

if (!fs.existsSync(iconsDir)) {
  fs.mkdirSync(iconsDir);
}

sizes.forEach(size => {
  const canvas = Canvas.createCanvas(size, size);
  const ctx = canvas.getContext('2d');
  
  // Background
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, size, size);
  
  // Draw a simple shield icon
  const center = size / 2;
  const radius = size * 0.35;
  
  // Shield
  ctx.beginPath();
  ctx.moveTo(center, center - radius);
  ctx.lineTo(center + radius * 0.75, center - radius * 0.25);
  ctx.lineTo(center + radius * 0.75, center + radius * 0.25);
  ctx.lineTo(center, center + radius * 0.75);
  ctx.lineTo(center - radius * 0.75, center + radius * 0.25);
  ctx.lineTo(center - radius * 0.75, center - radius * 0.25);
  ctx.closePath();
  
  ctx.fillStyle = '#10b981';
  ctx.fill();
  
  // Inner "CS"
  ctx.fillStyle = 'white';
  ctx.font = `${Math.floor(size * 0.4)}px Arial`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('CS', center, center);
  
  // Save
  const buffer = canvas.toBuffer('image/png');
  fs.writeFileSync(path.join(iconsDir, `icon${size}.png`), buffer);
  
  console.log(`Generated icon${size}.png`);
});

console.log('All icons generated successfully!');
