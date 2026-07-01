suppressPackageStartupMessages({ library(ggplot2) })

theme_thesis <- function(base_size = 11) {
  theme_classic(base_size = base_size) +
    theme(
      panel.grid.major.y = element_line(colour = "grey92", linewidth = 0.25),
      axis.ticks = element_line(linewidth = 0.35, colour = "grey30"),
      axis.line = element_line(linewidth = 0.35, colour = "grey30"),
      legend.title = element_blank(),
      legend.position = "bottom",
      plot.title = element_text(size = base_size + 1, colour = "grey10")
    )
}

default_palette_method <- function(methods) {
  base <- c("#1F78B4", "#E31A1C", "#33A02C", "#FF7F00",
            "#6A3D9A", "#B15928", "#A6CEE3", "#FB9A99")
  stats::setNames(base[seq_along(methods)], methods)
}

plot_imputation_overlay <- function(df, mask_start, mask_end, title = NULL,
                                    ylab = "Value", palette = NULL) {
  df$series <- as.character(df$series)
  methods <- setdiff(unique(df$series), "truth")
  if (is.null(palette)) palette <- default_palette_method(methods)
  truth <- df[df$series == "truth", , drop = FALSE]
  imp <- df[df$series != "truth", , drop = FALSE]
  imp$series <- factor(imp$series, levels = methods)
  ggplot() +
    annotate("rect", xmin = mask_start, xmax = mask_end, ymin = -Inf, ymax = Inf,
             fill = "grey94", colour = NA) +
    annotate("segment", x = c(mask_start, mask_end), xend = c(mask_start, mask_end),
             y = -Inf, yend = Inf, colour = "grey70", linewidth = 0.3, linetype = "dashed") +
    geom_line(data = truth, aes(x = timestamp, y = value),
              colour = "grey25", linewidth = 0.55) +
    geom_line(data = imp, aes(x = timestamp, y = value, colour = series),
              linewidth = 0.7, lineend = "round") +
    scale_colour_manual(values = palette, breaks = methods) +
    labs(title = title, x = NULL, y = ylab, colour = NULL) +
    theme_thesis()
}

save_plot <- function(p, path, width_in = 7, height_in = 3.8, dpi = 300) {
  ggsave(path, plot = p, width = width_in, height = height_in,
         units = "in", dpi = dpi, device = cairo_pdf)
  invisible(path)
}
