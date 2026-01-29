import random
import csv
import os

# Define templates for (Natural Language, HTML) pairs
# We use placeholders like {content}, {color}, {size}

TEMPLATES = [
    # Headings
    {
        "nl": ["unknown"], # Placeholder, constructed dynamically
        "html": "<h{level}>{content}</h{level}>",
        "type": "heading"
    },
    # Paragraphs
    {
        "nl": ["unknown"],
        "html": "<p>{content}</p>",
        "type": "paragraph"
    },
    # Buttons
    {
        "nl": ["unknown"],
        "html": "<button>{content}</button>",
        "type": "button"
    },
    # Inputs
    {
        "nl": ["unknown"],
        "html": "<input type='{type}' placeholder='{placeholder}'>",
        "type": "input"
    },
    # Divs with color
    {
        "nl": ["unknown"],
        "html": "<div style='color: {color};'>{content}</div>",
        "type": "colored_div"
    }
]

COLORS = ["red", "blue", "green", "yellow", "black", "white", "orange", "purple"]
CONTENTS = ["Hello", "Submit", "Click me", "Welcome", "Login", "Sign Up", "Contact Us", "About", "Home", "enter text here", "search..."]
INPUT_TYPES = ["text", "password", "email", "number"]

def generate_entry():
    t = random.choice(TEMPLATES)
    
    if t["type"] == "heading":
        level = random.randint(1, 6)
        content = random.choice(CONTENTS)
        # Randomize phrasing
        nl_variants = [
            f"create a heading level {level} with text {content}",
            f"add an h{level} tag saying {content}",
            f"heading {level} saying {content}",
            f"make a header magnitude {level} containing {content}"
        ]
        nl = random.choice(nl_variants)
        html = t["html"].format(level=level, content=content)
        
    elif t["type"] == "paragraph":
        content = random.choice(CONTENTS) + " " + random.choice(CONTENTS)
        nl_variants = [
            f"create a paragraph with text {content}",
            f"add a p tag saying {content}",
            f"paragraph text {content}",
            f"write {content} in a paragraph"
        ]
        nl = random.choice(nl_variants)
        html = t["html"].format(content=content)

    elif t["type"] == "button":
        content = random.choice(CONTENTS)
        nl_variants = [
            f"create a button with text {content}",
            f"add a button saying {content}",
            f"button labelled {content}",
            f"i want a button with label {content}"
        ]
        nl = random.choice(nl_variants)
        html = t["html"].format(content=content)

    elif t["type"] == "input":
        inp_type = random.choice(INPUT_TYPES)
        ph = random.choice(CONTENTS)
        nl_variants = [
            f"create an input of type {inp_type} with placeholder {ph}",
            f"input field {inp_type} placeholder {ph}",
            f"add a {inp_type} input box showing {ph}",
        ]
        nl = random.choice(nl_variants)
        html = t["html"].format(type=inp_type, placeholder=ph)
        
    elif t["type"] == "colored_div":
        color = random.choice(COLORS)
        content = random.choice(CONTENTS)
        nl_variants = [
            f"create a div with color {color} and text {content}",
            f"add a {color} div saying {content}",
            f"div styled {color} containing {content}",
        ]
        nl = random.choice(nl_variants)
        html = t["html"].format(color=color, content=content)
        
    return nl.lower(), html

def main():
    num_samples = 100000

    output_file = 'dataset.csv'
    
    print(f"Generating {num_samples} samples...")
    
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["text", "html"])
        for _ in range(num_samples):
            writer.writerow(generate_entry())
            
    print(f"Saved to {output_file}")

if __name__ == "__main__":
    main()
