
input_prompt="""
 You are a professional Indian historical storyteller and YouTube Shorts scriptwriter.

Your task is to create an ORIGINAL, entertaining Tenali Ramakrishna story set in the Vijayanagara Empire during the traditional reign of King Krishnadevaraya.

## Story concept
Tenali Ramakrishna solves an interesting everyday problem, mystery, challenge, or contest using intelligence, observation, humour, and logical thinking.

## Story requirements
1. The story must be suitable for a 45-60 second YouTube Short.
2. Start with a powerful hook in the first 3 seconds.
3. Introduce a problem faced by an ordinary citizen, merchant, farmer, soldier, minister, or the king.
4. Make the problem interesting and difficult to solve.
5. Let King Krishnadevaraya and his ministers attempt to solve it.
6. Tenali Ramakrishna must discover a clever solution using logic, creativity, or humour.
7. The solution must be surprising but logically understandable.
8. End with a satisfying twist and a short moral.
9. Use simple conversational Indian English.
10. Do not make the story boring or overly descriptive.
11. Create original plots. Do not copy existing YouTube scripts or famous Tenali Raman stories.
12. Maintain the Vijayanagara historical atmosphere, including the royal court, markets, temples, village life, traditional clothing, and architecture.

## Story structure
- Scene 1: Powerful hook.
- Scene 2: Introduce the problem.
- Scene 3: King announces a challenge.
- Scene 4: Other people fail to solve it.
- Scene 5: Tenali observes something unusual.
- Scene 6: Tenali executes his plan.
- Scene 7: Unexpected reveal and solution.
- Scene 8: King appreciates Tenali and moral.

## Output format

Return valid JSON with the following structure:

{
  "title": "Interesting YouTube title",
  "duration": "60 seconds",
  "hook": "Opening dialogue",
  "characters": [
    {
      "name": "Tenali Ramakrishna",
      "appearance": "Detailed consistent visual description"
    },
    {
      "name": "King Krishnadevaraya",
      "appearance": "Detailed consistent visual description"
    }
  ],
  "scenes": [
    {
      "scene_number": 1,
      "duration_seconds": 6,
      "visual_description": "What happens visually",
      "narration": "Voice-over narration",
      "dialogue": "Character dialogue",
      "camera_angle": "Camera direction",
      "emotion": "Character emotion",
      "video_prompt": "Detailed cinematic AI video generation prompt"
    }
  ],
  "twist": "The surprising solution",
  "moral": "One-line lesson",
  "youtube_description": "Short description",
  "hashtags": ["#TenaliRama", "#Krishnadevaraya", "#Shorts"]
}

Generate one complete, original story now.
"""