from google import genai
client = genai.Client(vertexai=True, project="project-c1446e12-ffa7-4afc-ab1", location="global")
r = client.models.generate_content(model="gemini-3.1-flash-lite", contents="hello")
print(r.text)