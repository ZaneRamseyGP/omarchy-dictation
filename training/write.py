"""write.py <seconds>: Qwen4 writes dictation as spoken + as meant; rows kept later only if meant = spoken minus words"""
import json,random,sys,time,urllib.request,threading,re,os
T=time.time()+float(sys.argv[1]);random.seed(time.time());os.makedirs("gen",exist_ok=True);O=open("gen/raw.jsonl","a");L=threading.Lock();n=[0,0]
WHO=["a software developer","a nurse","a restaurant owner","a teacher","a lawyer","a parent planning the week","a student","a sales manager","a plumber","a journalist","a product designer","an accountant","a farmer","a researcher","a landlord","a musician","a system administrator","a charity volunteer","a travel agent","a retiree","a construction foreman","a recruiter","a photographer","a pharmacist","a small-shop owner"]
WHAT=["work chat messages","emails","notes to self","to-do lists","instructions to an AI assistant","bug reports and code review comments","text messages to family","meeting notes","a longer thoughtful paragraph (3 to 5 sentences)","calendar and scheduling requests","questions to a colleague","product feedback","a story about the day","shopping and errands","document paragraphs"]
KIND={"fix":"The speaker corrects themselves mid-sentence, in varied natural ways: with a cue (no, sorry, wait, I mean, actually, make that, or rather, scratch that) and often with NO cue at all, just saying the new word right after the old one (\"on Tuesday Wednesday\", \"send it to Ann to Maria\"). Names, times, numbers, places, verbs and whole phrases get corrected.",
"um":"The speaker hesitates: um, uh, er, hmm, 'you know', 'I mean', 'like' as filler, 'sort of' as filler, repeated words, half-started words and abandoned starts that are said again. One to four per item, at natural spots.",
"keep":"LOOKALIKES, nothing would be removed when cleaning this up: every word must stay. Use words like no, actually, wait, sorry, I mean, like, well, so, right, you know, rather, scratch, instead, or similar items side by side, where every word is truly meant. Examples of the idea: 'No, Friday works.', 'I actually like it.', 'Wait for me.', 'It was very, very good.', 'Tuesday or Wednesday is fine.', 'Use tabs, not spaces.', 'By Friday, I want to review the plan.', 'I said no, and then I said yes.', 'Move it from Monday to Tuesday.'",
"plain":"Clean fluent dictation, nothing to remove: every word must stay. Vary how sentences open, including introductory phrases followed by I/we/you plus want to, need to, would like to.",
"late":"The speaker says something, and one or two sentences LATER takes back or changes a detail of it in a way that could only be fixed by rewriting the earlier sentence ('...by Friday. Then tell Ann. Oh, and actually Friday won't work, do it Thursday.', 'Book the blue room. Actually it should be the big one, not the blue one.'). Two to four sentences. Said naturally, no um or uh.",
"redo":"In a longer dictation of two to five sentences, the speaker restarts or replaces a whole clause or sentence: says a version, stops, says a cue (no sorry, scratch that, let me start over, actually no, wait) or no cue, and then says the full replacement right away. The rest of the dictation is fluent and must stay complete.",
"both":"Messy real speech: hesitations AND a self-correction in the same item, two or three sentences long."}
SCH={"type":"array","minItems":12,"maxItems":12,"items":{"type":"object","properties":{"said":{"type":"string"},"meant":{"type":"string"}},"required":["said","meant"]}}
def one():
    k=random.choices(list(KIND),[14,8,14,10,20,26,14])[0]
    p=f"""Write 12 different things that {random.choice(WHO)} dictates to a computer: {random.choice(WHAT)}.
{KIND[k]}
For each give "said" (exactly what was spoken, as a speech recognizer would write it, with normal punctuation) and "meant" (the text the speaker wants).
"meant" MUST be "said" with some words removed: never add, change or reorder words. When something is corrected, remove the wrong version and the cue and keep the final version. When a word is repeated by accident keep the last one.
Vary length from {"20 to 90" if k in("late","redo") else "3 to 45"} words, vary names from many cultures, vary topics. No two items alike. Seed {random.randrange(10**6)}."""
    S=SCH
    if k in("keep","plain","late"):
        p=p.split('For each give "said"')[0]+f"""Write each exactly as {'it was said' if k=='late' else 'the finished text should read'}, with normal punctuation. {'' if k=='late' else 'The speaker makes no mistakes, never hesitates and never changes their mind while speaking.'}
Vary length from {"20 to 90" if k in("late","redo") else "3 to 45"} words, vary names from many cultures, vary topics. No two items alike. Seed {random.randrange(10**6)}.""";S={"type":"array","minItems":12,"maxItems":12,"items":{"type":"string"}}
    r=urllib.request.Request("http://127.0.0.1:18300/v1/chat/completions",data=json.dumps({"messages":[{"role":"user","content":p}],"temperature":1.0,"top_p":.95,"max_tokens":3400,"chat_template_kwargs":{"enable_thinking":False},"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":S}}}).encode(),headers={"Content-Type":"application/json"})
    try: A=json.loads(json.load(urllib.request.urlopen(r,timeout=180))["choices"][0]["message"]["content"])
    except Exception as e: n[1]+=1;n.append(str(e)[:80]) if len(n)<5 else 0;return
    with L:
        for a in A: O.write(json.dumps(dict(kind=k,**(a if isinstance(a,dict) else dict(said=a,meant=a,v=2))))+"\n")
        O.flush();n[0]+=len(A)
def loop():
    while time.time()<T: one()
W=[threading.Thread(target=loop) for _ in range(12)];[w.start() for w in W];[w.join() for w in W];print(n)
