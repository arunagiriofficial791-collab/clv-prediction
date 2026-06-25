# Career Path Prediction Website

A web-based application to predict career paths based on student interests, skills, academic stream, and scores.

## 📁 Project Files

- `index.html` - Main HTML structure
- `style.css` - Styling and design
- `script.js` - Prediction logic and interactivity

## 🚀 Quick Start

### Step 1: Set Up in VS Code
```
1. Create a folder: career-path-prediction
2. Add the 3 files (index.html, style.css, script.js)
3. Open in VS Code
```

### Step 2: Run the Website
```
Option A: Right-click index.html → Open with Live Server
Option B: Use Python: python -m http.server 8000
Option C: Double-click index.html in file explorer
```

## 🎯 Features

✅ Student interest & skill selection
✅ Academic stream & score input
✅ AI-powered career matching (10+ careers)
✅ Match score calculation
✅ Responsive design (mobile-friendly)
✅ Real-time validation

## 📊 How It Works

1. **User Input**: Student selects interests, skills, stream, score
2. **Algorithm**: System compares against career database
3. **Scoring**: Calculates match % based on:
   - Interest alignment (25 pts each)
   - Skill match (20 pts each)
   - Academic requirements
   - Stream compatibility
4. **Results**: Top 5 careers displayed with match %

## 🛠️ Customization

### Add New Careers
Edit `script.js` and add to `careerDatabase` array:

```javascript
{
    name: "Career Name",
    description: "What they do",
    requiredInterests: ["interest1", "interest2"],
    requiredSkills: ["skill1", "skill2"],
    streams: ["engineering"],
    minScore: 6.0,
    image: "🎓"
}
```

### Add New Interests/Skills
Update checkboxes in `index.html`:

```html
<label><input type="checkbox" name="interest" value="new-interest"> New Interest</label>
```

## 📱 Tech Stack

- HTML5 (Structure)
- CSS3 (Styling + Animations)
- Vanilla JavaScript (Logic)
- No external dependencies

## 🔧 Deployment

### GitHub Pages (Easy)
1. Push to GitHub repo
2. Enable GitHub Pages in settings
3. Access via: `yourusername.github.io/career-path-prediction`

### Other Options
- Netlify (drag & drop deploy)
- Vercel (git-based)
- Any static hosting

## 📝 Future Enhancements

- [ ] Add backend database (MongoDB)
- [ ] User accounts & history
- [ ] More careers (20+)
- [ ] PDF report download
- [ ] Email results
- [ ] Admin panel to manage careers
- [ ] Career resources/links
- [ ] Better analytics

## 💡 Tips for VS Code

1. Install "Live Server" extension
2. Install "Prettier" for code formatting
3. Use Terminal → New Terminal to run server
4. Press F5 to open in browser

## ❓ Troubleshooting

**Page not loading?**
- Check all 3 files in same folder
- Clear browser cache (Ctrl+Shift+Del)

**Styles not showing?**
- Ensure style.css in same directory
- Reload page (Ctrl+F5)

**Careers not showing?**
- Check browser console (F12)
- Verify script.js has no errors

---

**Ready to build?** Start with modifying the careers in `script.js` to match your requirements! 🚀
