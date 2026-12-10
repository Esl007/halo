"""CPU-only: strip the training-only {% generation %} tags from the chat template on the volume,
back up the original, and verify the result parses with plain jinja2."""
import modal

app = modal.App("qwen38-patch")
vol = modal.Volume.from_name("qwen38-weights")
img = modal.Image.debian_slim(python_version="3.12").pip_install("jinja2")


@app.function(image=img, volumes={"/vol": vol}, timeout=300)
def patch():
    import re, shutil
    p = "/vol/qwen38/chat_template.jinja"
    shutil.copy(p, p + ".orig")
    t = open(p).read()
    n1 = len(re.findall(r"\{%-?\s*generation\s*-?%\}", t))
    n2 = len(re.findall(r"\{%-?\s*endgeneration\s*-?%\}", t))
    t2 = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", t)
    open(p, "w").write(t2)
    import jinja2
    env = jinja2.Environment()
    try:
        env.parse(t2)
        parse_ok = True
        err = ""
    except jinja2.TemplateSyntaxError as e:
        parse_ok, err = False, str(e)
    vol.commit()
    print(f"stripped generation tags: {n1} open, {n2} close; plain-jinja2 parse_ok={parse_ok} {err}")
    assert n1 > 0 and parse_ok, "template patch did not succeed"
