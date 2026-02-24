"""
Visualize cross-lingual transfer results
"""

import json

def create_comparison_report():
    """Create HTML report comparing results"""
    
    with open("stage1_english_results.json", 'r', encoding='utf-8') as f:
        stage1 = json.load(f)
    
    with open("stage2_tamil_results.json", 'r', encoding='utf-8') as f:
        stage2 = json.load(f)
    
    html = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Cross-Lingual Transfer Results</title>
    <style>
        body { font-family: Arial; margin: 20px; }
        .container { max-width: 1200px; margin: auto; }
        .stage { margin: 20px 0; padding: 20px; border: 1px solid #ddd; }
        .sample { margin: 10px 0; padding: 10px; background: #f5f5f5; }
        h1 { color: #333; }
        h2 { color: #666; }
        .original { color: #0066cc; }
        .generated { color: #009900; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Cross-Lingual Transfer Learning Results</h1>
        <p>English → Tamil Summarization using LLaMA2</p>
        
        <div class="stage">
            <h2>Stage 1: English Pre-training</h2>
            <p>Total samples: """ + str(len(stage1)) + """</p>
"""
    
    # Add English samples
    for i, item in enumerate(stage1[:3]):
        html += f"""
            <div class="sample">
                <strong>Sample {i+1} (ID: {item.get('id', 'N/A')})</strong><br>
                <span class="original">Original: {item.get('original_summary', 'N/A')[:200]}...</span><br>
                <span class="generated">Generated: {item.get('generated_summary', 'N/A')[:200]}...</span>
            </div>
"""
    
    html += """
        </div>
        
        <div class="stage">
            <h2>Stage 2: Tamil Fine-tuning</h2>
            <p>Total samples: """ + str(len(stage2)) + """</p>
"""
    
    # Add Tamil samples
    for i, item in enumerate(stage2[:3]):
        html += f"""
            <div class="sample">
                <strong>Sample {i+1} (ID: {item.get('id', 'N/A')})</strong><br>
                <span class="original">Original: {item.get('original_summary', 'N/A')[:200]}...</span><br>
                <span class="generated">Generated: {item.get('generated_summary', 'N/A')[:200]}...</span>
            </div>
"""
    
    html += """
        </div>
    </div>
</body>
</html>
"""
    
    with open("results_report.html", 'w', encoding='utf-8') as f:
        f.write(html)
    
    print("✓ Report created: results_report.html")

if __name__ == "__main__":
    create_comparison_report()
