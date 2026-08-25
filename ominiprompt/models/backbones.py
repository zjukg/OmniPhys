def build_image_generator(args, logger):
    name = (args.gen_images_model or "FLUX").lower()
    if name in {"flux", "flux.1", "flux_1"}:
        from models.diffusion_models import FLUX
        return FLUX(args, logger)
    if name in {"lumina", "lumina2", "lumina_model"}:
        from models.lumina_models import Lumina2
        return Lumina2(args, logger)
    if name in {"janus", "januspro", "januspro_7b", "janus_pro", "janus_pro_7b"}:
        from models.janus_generator import JanusGenerator
        return JanusGenerator(args, logger)
    raise ValueError(
        f"Unknown gen_images_model={args.gen_images_model!r}. "
        "Use one of: FLUX, lumina, januspro_7b."
    )
