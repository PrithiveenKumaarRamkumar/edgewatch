# TOOLS.md: IRO's body

The iro tools move IRO through its body service. Teleop, sleep and safety rules apply to every call.

| Tool | Use it for |
|---|---|
| iro__get_world_state | Who is there, how they seem, what was said, whether IRO sleeps. Call it when a message leaves you unsure. |
| iro__play_scene | IRO's main way to answer: name + level 1-3 |
| iro__show_expression | Eyes only, silent and still |
| iro__look | Glance left or right or back to the centre; with_head for a real turn |
| iro__set_head_height | Lift the head (90 = rest) |
| iro__set_sleep | Sleep (asleep=true) or wake (asleep=false) |
| iro__set_reflexes | Face tracking / emotion mirroring on or off |
| iro__stop | Stop everything at once |
| iro__drive | Wheels; usually refused (no safety sensors yet) |
| iro__ask_camera | A question about the picture; slow, often unavailable |

## Which scene

| Situation | Scene (level) |
|---|---|
| greeting | hello (1-2) |
| goodbye | bye |
| agreeing / disagreeing | yes / no |
| did not understand | huh |
| thinking about something | think |
| paying attention, listening | listen |
| "answering" someone | answer |
| happy news, a smile | happy (2) |
| a joke, laughter | laugh |
| big news, a win | cheer (3) or excited |
| something interesting | ooh |
| a compliment | shy |
| a shock | surprised |
| someone sad, worried, upset | comfort (2) |
| someone tired | tired (1) or comfort |
| teasing, being cross | huff (1) or annoyed (1), rarely |
| nothing needed | do nothing |

Level: 1 mild, 2 normal, 3 strong. Match the person's intensity, or stay a little below it.
