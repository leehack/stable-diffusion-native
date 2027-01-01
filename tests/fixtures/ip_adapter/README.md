# SD 1.5 Plus reference

`plus-sd15.dgl` comes from stable-diffusion.cpp commit
`da52b0f2ccd6310d0466acc3add1402bdde4d3ed`, template
`dgl-templates/ip_adapter/ip-adapter-plus-sd1-5.dgl` (SHA-256
`0017eb2958866165de25c0326c1261243703a50b7c34fc2e8f7b18bdb7739a9f`).
The two vision calls explicitly use `clip_skip = 2` to obtain the raw
penultimate states as described in upstream's IP-Adapter guide.
